package org.brain4j.core;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import org.brain4j.core.importing.format.impl.OnnxFormat;
import org.brain4j.core.model.impl.Graph;
import org.brain4j.core.importing.onnx.ProtoOnnx.AttributeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.AttributeProto.AttributeType;
import org.brain4j.core.importing.onnx.ProtoOnnx.GraphProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.ModelProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.OperatorSetIdProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto.DataType;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorShapeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TypeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.ValueInfoProto;
import org.brain4j.math.Tensors;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checks standard ONNX input conventions independently of Brain4J's exporter.
 */
class OnnxImportTest {

    @TempDir
    Path directory;

    @Test
    void gemmRespectsTranspositionAndBothScaleFactors() throws IOException {
        NodeProto.Builder node = operator("Gemm", "weights", "bias")
            .addAttribute(integer("transB", 1))
            .addAttribute(decimal("alpha", 2))
            .addAttribute(decimal("beta", 0.5f));

        Tensor result = run(Tensors.matrix(1, 2, 1, 2), node,
            floats("weights", Tensors.matrix(2, 2, 1, 2, 3, 4)), floats("bias", Tensors.vector(2, 4)));
        assertArrayEquals(new float[] {11, 24}, result.data());
    }

    @Test
    void reexportKeepsADeclaredTwoDimensionalInput() throws IOException {
        Tensor input = Tensors.matrix(2, 2, 1, 2, 3, 4);
        run(input, operator("Gemm", "weights"),
            floats("weights", Tensors.matrix(2, 2, 1, 0, 0, 1)));

        File source = directory.resolve("external.onnx").toFile();
        Graph imported = new OnnxFormat().deserialize(source);
        File reexported = directory.resolve("reexport.onnx").toFile();
        new OnnxFormat().serialize(imported, reexported);

        ModelProto model = ModelProto.parseFrom(Files.readAllBytes(reexported.toPath()));
        assertEquals(2, model.getGraph().getInput(0).getType().getTensorType().getShape().getDimCount());
        assertEquals(2, model.getGraph().getOutput(0).getType().getTensorType().getShape().getDimCount());
    }

    @Test
    void convolutionAddsBiasAlongTheChannelAxis() throws IOException {
        Tensor input = Tensors.create(new int[] {1, 1, 1, 2}, 1, 3);
        Tensor filters = Tensors.create(new int[] {2, 1, 1, 1}, 2, -1);
        Tensor result = run(input, operator("Conv", "filters", "bias"),
            floats("filters", filters), floats("bias", Tensors.vector(10, 20)));
        assertArrayEquals(new int[] {1, 2, 1, 2}, result.shape().dims());
        assertArrayEquals(new float[] {12, 16, 19, 17}, result.data());
    }

    @Test
    void softmaxUsesTheRequestedAxis() throws IOException {
        Tensor input = Tensors.create(new int[] {1, 2, 3}, 1, 2, 3, 4, 5, 6);
        Tensor result = run(input, operator("Softmax").addAttribute(integer("axis", 1)));
        assertArrayEquals(new float[] {0.04742587f, 0.04742587f, 0.04742587f, 0.95257413f, 0.95257413f, 0.95257413f},
            result.data(), 1e-6f);
    }

    @Test
    void reshapeExpandAndReductionFollowOnnxAxisRules() throws IOException {
        Tensor input = Tensors.create(new int[] {1, 2, 3}, 1, 2, 3, 4, 5, 6);
        Tensor expanded = run(input, operator("Expand", "shape"), integers("shape", 1, 1, 3));
        assertArrayEquals(input.shape().dims(), expanded.shape().dims());
        assertArrayEquals(input.data(), expanded.data());
        Tensor reshaped = run(input, operator("Reshape", "shape"), integers("shape", 0, -1));
        assertArrayEquals(new int[] {1, 6}, reshaped.shape().dims());
        Tensor result = run(input, operator("ReduceSum", "axes").addAttribute(integer("keepdims", 0)),
            integers("axes", 1, -1));
        assertArrayEquals(new int[] {1}, result.shape().dims());
        assertArrayEquals(new float[] {21}, result.data());
    }

    @Test
    void sliceSupportsSparseAxesAndOmittedSteps() throws IOException {
        Tensor input = Tensors.create(new int[] {1, 2, 3}, 1, 2, 3, 4, 5, 6);
        Tensor result = run(input, operator("Slice", "starts", "ends", "axes"),
            integers("starts", 1), integers("ends", 3), integers("axes", -1));
        assertArrayEquals(new int[] {1, 2, 2}, result.shape().dims());
        assertArrayEquals(new float[] {2, 3, 5, 6}, result.data());
    }

    private Tensor run(Tensor input, NodeProto.Builder node, TensorProto... initializers) throws IOException {
        TensorShapeProto.Builder shape = TensorShapeProto.newBuilder();

        for (int dim : input.shape().dims()) {
            shape.addDim(TensorShapeProto.Dimension.newBuilder().setDimValue(dim));
        }

        TypeProto.Builder type = TypeProto.newBuilder().setTensorType(TypeProto.Tensor.newBuilder()
            .setElemType(DataType.FLOAT_VALUE).setShape(shape));
        GraphProto.Builder graph = GraphProto.newBuilder().setName("external")
            .addInput(ValueInfoProto.newBuilder().setName("x").setType(type))
            .addNode(node).addOutput(ValueInfoProto.newBuilder().setName("y"));

        for (TensorProto tensor : initializers) {
            graph.addInitializer(tensor);
        }

        Path file = directory.resolve("external.onnx");
        ModelProto model = ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
            .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(13)).build();
        Files.write(file, model.toByteArray());
        return new OnnxFormat().deserialize(file.toFile()).predict(new StatesCache(), input)[0];
    }

    private static NodeProto.Builder operator(String op, String... parameters) {
        NodeProto.Builder node = NodeProto.newBuilder().setOpType(op).addInput("x").addOutput("y");

        for (String name : parameters) {
            node.addInput(name);
        }

        return node;
    }

    private static AttributeProto.Builder integer(String name, int value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder decimal(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.FLOAT).setF(value);
    }

    private static TensorProto integers(String name, int... values) {
        TensorProto.Builder tensor = TensorProto.newBuilder().setName(name).setDataType(DataType.INT64_VALUE)
            .addDims(values.length);

        for (int value : values) {
            tensor.addInt64Data(value);
        }

        return tensor.build();
    }

    private static TensorProto floats(String name, Tensor value) {
        TensorProto.Builder tensor = TensorProto.newBuilder().setName(name).setDataType(DataType.FLOAT_VALUE);

        for (int dim : value.shape().dims()) {
            tensor.addDims(dim);
        }

        for (float element : value.data()) {
            tensor.addFloatData(element);
        }

        return tensor.build();
    }
}
