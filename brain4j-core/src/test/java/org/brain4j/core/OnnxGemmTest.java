package org.brain4j.core;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import org.brain4j.core.importing.format.impl.OnnxFormat;
import org.brain4j.core.importing.io.OnnxIO;
import org.brain4j.core.importing.onnx.ProtoOnnx.AttributeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.GraphProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.ModelProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.OperatorSetIdProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorShapeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TypeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.ValueInfoProto;
import org.brain4j.core.layer.Node;
import org.brain4j.core.model.impl.Graph;
import org.brain4j.math.Tensors;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.impl.GemmOperation;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxGemmTest {
    @TempDir
    Path directory;

    @Test
    void squareWeightsRespectTransB() throws IOException {
        checkImport(gemm().addInput("C").addAttribute(flag("transB")), 10, 7, 4, 1);
        checkImport(gemm().addInput("C"), 6, 9, 2, -1);
    }

    @Test
    void biasCanBeOmittedOrEmpty() throws IOException {
        checkImport(gemm().addAttribute(flag("transB")), 9, 6, 3, 0);
        checkImport(gemm().addAttribute(flag("transB")).addInput(""), 9, 6, 3, 0);
    }

    @Test
    void invalidInputCountsAreRejected() {
        var missing = gemm().clearInput().addInput("A").build();
        var extra = gemm().addInput("C").addInput("D").build();
        assertThrows(IllegalArgumentException.class, () -> OnnxIO.decode(missing));
        assertThrows(IllegalArgumentException.class, () -> OnnxIO.decode(extra));
    }

    @Test
    void incompatibleDimensionsDoNotTriggerAnImplicitTranspose() {
        var op = OnnxIO.decode(gemm().addInput("C").build());
        assertThrows(IllegalArgumentException.class, () ->
            op.compute(Tensors.zeros(1, 2), Tensors.zeros(3, 2), Tensors.zeros(3)));
    }

    @Test
    void transposesAndScalingSurviveExportAndBackward() {
        var node = gemm().addInput("C")
            .addAttribute(scale("beta", -2)).addAttribute(flag("transA"))
            .addAttribute(scale("alpha", 0.5f)).addAttribute(flag("transB"));
        var encoded = gemm().addInput("C");
        OnnxIO.encode(OnnxIO.decode(node.build()), encoded);
        var op = OnnxIO.decode(encoded.build());

        Tensor a = Tensors.matrix(3, 2, 1, 4, 2, 5, 3, 6).withGrad();
        Tensor b = Tensors.matrix(2, 3, 1, 0, 1, 0, 2, 1).withGrad();
        Tensor c = Tensors.vector(1, 2).withGrad();
        Tensor y = a.forward(op, b, c);
        assertArrayEquals(new float[] {0, -0.5f, 3, 4}, y.data());
        y.backward(Tensors.matrix(2, 2, 1, 2, 3, 4));
        assertArrayEquals(new float[] {0.5f, 1.5f, 2, 4, 1.5f, 3.5f}, a.grad().data());
        assertArrayEquals(new float[] {6.5f, 8.5f, 10.5f, 9, 12, 15}, b.grad().data());
        assertArrayEquals(new int[] {2}, c.grad().shape().dims());
        assertArrayEquals(new float[] {-8, -12}, c.grad().data());
    }

    @Test
    void bothInputsReceiveGradientsWithoutBias() {
        var op = OnnxIO.decode(gemm().addAttribute(flag("transB")).build());
        Tensor a = Tensors.matrix(1, 2, 1, 2).withGrad();
        Tensor b = Tensors.matrix(2, 2, 1, 4, 2, 2).withGrad();
        a.forward(op, b).backward(Tensors.matrix(1, 2, 3, 5));
        assertArrayEquals(new float[] {13, 22}, a.grad().data());
        assertArrayEquals(new float[] {3, 6, 5, 10}, b.grad().data());
    }

    @Test
    void nativeGemmPreservesDirectAndChainedGradients() {
        var op = new GemmOperation();
        Tensor b = Tensors.matrix(3, 2, 1, 4, 2, 2, 1, 1);
        Tensor c = Tensors.ones(3);
        Tensor x = Tensors.matrix(1, 2, 1, 2).withGrad();
        op.compute(x, b, c).backward();
        assertArrayEquals(new float[] {4, 7}, x.grad().data());

        Tensor a = Tensors.matrix(1, 2, 1, 2).withGrad();
        a.mul(2).forward(op, b, c).backward();
        assertArrayEquals(new float[] {8, 14}, a.grad().data());
    }

    @Test
    void nativeGemmExportsTheInferredOrientation() {
        Tensor b = Tensors.matrix(3, 2, 1, 4, 2, 2, 1, 1);
        var layer = new OnnxFormat.OnnxOperationLayer(new GemmOperation(), List.of("A", "B", "C"),
            Map.of("B", b, "C", Tensors.ones(3)));
        var graph = Graph.of(layer.apply(Node.input(Shape.of(2))));
        var format = new OnnxFormat();
        var saved = directory.resolve("native.onnx").toFile();
        format.serialize(graph, saved);
        var result = format.deserialize(saved).predict(new StatesCache(false), Tensors.matrix(1, 2, 1, 2));
        assertArrayEquals(new float[] {10, 7, 4}, result[0].data());
    }

    private static NodeProto.Builder gemm() {
        return NodeProto.newBuilder().setOpType("Gemm").addInput("A").addInput("B").addOutput("Y");
    }

    private static AttributeProto flag(String name) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(1).build();
    }

    private static AttributeProto scale(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.FLOAT).setF(value).build();
    }

    private void checkImport(NodeProto.Builder node, float... expected) throws IOException {
        var dim = TensorShapeProto.Dimension.newBuilder().setDimValue(2);
        var type = TypeProto.newBuilder().setTensorType(TypeProto.Tensor.newBuilder()
            .setElemType(TensorProto.DataType.FLOAT_VALUE)
            .setShape(TensorShapeProto.newBuilder().addDim(dim).addDim(dim)));
        var graph = GraphProto.newBuilder().setName("linear").addNode(node)
            .addInput(ValueInfoProto.newBuilder().setName("A").setType(type))
            .addOutput(ValueInfoProto.newBuilder().setName("Y").setType(type))
            .addInitializer(TensorProto.newBuilder().setName("B").setDataType(TensorProto.DataType.FLOAT_VALUE)
                .addDims(2).addDims(2).addAllFloatData(List.of(1f, 4f, 2f, 2f)));
        if (node.getInputList().contains("C")) {
            graph.addInitializer(TensorProto.newBuilder().setName("C").setDataType(TensorProto.DataType.FLOAT_VALUE)
                .addDims(2).addFloatData(1).addFloatData(1));
        }

        var model = ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
            .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18));
        var format = new OnnxFormat();
        Path file = Files.write(directory.resolve("linear.onnx"), model.build().toByteArray());
        var imported = format.deserialize(file.toFile());
        Tensor input = Tensors.matrix(2, 2, 1, 2, -1, 1);
        assertArrayEquals(expected, imported.predict(new StatesCache(false), input)[0].data());

        format.serialize(imported, file.toFile());
        var saved = ModelProto.parseFrom(Files.readAllBytes(file)).getGraph();
        assertEquals(2, saved.getInput(0).getType().getTensorType().getShape().getDimCount());
        assertEquals(2, saved.getOutput(0).getType().getTensorType().getShape().getDimCount());
        assertArrayEquals(expected, format.deserialize(file.toFile()).predict(new StatesCache(false), input)[0].data());
    }
}
