package org.brain4j.core;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import com.google.protobuf.ByteString;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import org.brain4j.core.importing.format.impl.OnnxFormat;
import org.brain4j.core.importing.format.impl.OnnxFormat.OnnxOperationLayer;
import org.brain4j.core.importing.io.OnnxIO;
import org.brain4j.core.importing.onnx.ProtoOnnx.GraphProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.ModelProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto.DataType;
import org.brain4j.core.layer.Node;
import org.brain4j.core.layer.impl.GraphConvLayer;
import org.brain4j.core.layer.impl.utility.SelectLayer;
import org.brain4j.core.model.impl.Graph;
import org.brain4j.math.Tensors;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.impl.BroadcastOperation;
import org.brain4j.math.tensor.autograd.impl.ScalarArithmeticOperation;
import org.brain4j.math.tensor.autograd.impl.ScalarArithmeticOperation.Kind;
import org.brain4j.math.tensor.autograd.impl.ScalarPowOperation;
import org.brain4j.math.tensor.autograd.impl.SubOperation;
import org.brain4j.math.tensor.autograd.impl.SumOperation;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Checks the ONNX wire format and execution of operations with constant inputs.
 */
class OnnxConstantInputTest {

    private final OnnxFormat format = new OnnxFormat();

    @TempDir
    Path directory;

    @Test
    void graphConvolutionPreservesInputOrderAndSharedDependencies() throws IOException {
        Node features = Node.input(Shape.of(3, 2));
        Node adjacency = Node.input(Shape.of(3, 3));
        GraphConvLayer layer = new GraphConvLayer(1);
        Graph graph = Graph.of(layer.apply(features, adjacency));
        layer.param("weights").set(2, 0, 0);
        layer.param("weights").set(-1, 1, 0);
        layer.param("bias").set(0.5f, 0);

        File file = directory.resolve("gcn.onnx").toFile();
        format.serialize(graph, file);
        ModelProto model = ModelProto.parseFrom(Files.readAllBytes(file.toPath()));
        assertEquals(13, model.getOpsetImport(0).getVersion());
        GraphProto proto = model.getGraph();
        Set<String> available = new HashSet<>();
        proto.getInputList().forEach(input -> available.add(input.getName()));
        proto.getInitializerList().forEach(tensor -> available.add(tensor.getName()));

        for (NodeProto node : proto.getNodeList()) {
            assertTrue(available.containsAll(node.getInputList()), node.getName());
            available.addAll(node.getOutputList());
        }

        NodeProto sum = find(proto, "ReduceSum");
        assertEquals(1, sum.getAttributeCount());
        assertEquals("keepdims", sum.getAttribute(0).getName());
        assertEquals(0, sum.getAttribute(0).getI());
        assertEquals(List.of(2L), parameter(proto, sum).getInt64DataList());
        TensorProto exponent = parameter(proto, find(proto, "Pow"));
        assertEquals(0, exponent.getDimsCount());
        assertEquals(-0.5, exponent.getDoubleData(0));

        Graph loaded = format.deserialize(file);
        Tensor x = Tensors.create(new int[] {1, 3, 2}, 1, 2, 3, 4, 5, 6);
        Tensor a = Tensors.create(new int[] {1, 3, 3}, 0, 1, 0, 1, 0, 1, 0, 1, 0);
        Tensor[] expected = graph.predict(new StatesCache(), x, a);
        Tensor[] actual = loaded.predict(new StatesCache(), x, a);
        assertEquals(2, actual.length);
        assertArrayEquals(expected[0].data(), actual[0].data(), 1e-6f);
        assertArrayEquals(a.data(), actual[1].data());

        Tensor featuresBatch = x.concat(x, 0);
        Tensor adjacencyBatch = a.concat(a, 0);
        Tensor batchResult = graph.predict(new StatesCache(), featuresBatch, adjacencyBatch)[0];

        for (Graph copy : List.of(loaded, loaded.copy(), loaded.fork(null))) {
            Tensor[] batch = copy.predict(new StatesCache(), featuresBatch, adjacencyBatch);
            assertArrayEquals(batchResult.data(), batch[0].data(), 1e-6f);
            assertArrayEquals(adjacencyBatch.data(), batch[1].data());
        }

        File reexport = directory.resolve("reexport.onnx").toFile();
        format.serialize(loaded, reexport);
        Graph reloaded = format.deserialize(reexport);
        assertArrayEquals(expected[0].data(), reloaded.predict(new StatesCache(), x, a)[0].data(), 1e-6f);
    }

    @Test
    void meanAndExpandedContextPreserveValuesAndGradients() throws IOException {
        Node input = Node.input(Shape.of(2, 3));
        Graph graph = Graph.of(new SelectLayer(0) {
            /**
             * {@inheritDoc}
             */
            @Override
            public Tensor[] forward(StatesCache cache, Tensor... inputs) {
                Tensor x = inputs[0];
                Tensor context = x.mean(1, false).unsqueeze(1).broadcast(new int[] {1, 4, 3});
                return tensors(context, x.sum(-1, true), x.mean());
            }
        }.apply(input));

        File file = directory.resolve("context.onnx").toFile();
        format.serialize(graph, file);
        GraphProto proto = ModelProto.parseFrom(Files.readAllBytes(file.toPath())).getGraph();
        TensorProto shape = parameter(proto, find(proto, "Expand"));
        assertEquals(DataType.INT64_VALUE, shape.getDataType());
        assertEquals(List.of(1L, 4L, 3L), shape.getInt64DataList());
        assertEquals(0, find(proto, "Reshape").getAttributeCount());

        Graph loaded = format.deserialize(file);
        Tensor x = Tensors.create(new int[] {1, 2, 3}, 1, 2, 3, 4, 5, 6);
        Tensor[] results = loaded.predict(StatesCache.withTraining(), x);
        assertArrayEquals(new int[] {1, 4, 3}, results[0].shape().dims());
        assertArrayEquals(new float[] {2.5f, 3.5f, 4.5f, 2.5f, 3.5f, 4.5f, 2.5f, 3.5f, 4.5f, 2.5f, 3.5f, 4.5f},
            results[0].data());
        assertArrayEquals(new int[] {1, 2, 1}, results[1].shape().dims());
        assertArrayEquals(new float[] {6, 15}, results[1].data());
        assertArrayEquals(new float[] {3.5f}, results[2].data());
        assertEquals(0, loaded.output().get(2).outputShapes().getFirst().rank());
        results[0].backward(Tensors.ones(1, 4, 3));
        assertArrayEquals(new float[] {2, 2, 2, 2, 2, 2}, x.grad().data());
    }

    @Test
    void scalarArithmeticRoundTripsWithTheOriginalDouble() throws IOException {
        Map<Kind, String> types = Map.of(
            Kind.ADD, "Add", Kind.SUBTRACT, "Sub", Kind.MULTIPLY, "Mul", Kind.DIVIDE, "Div"
        );
        Node output = Node.input(Shape.of(2));
        double value = 0.1;

        for (Kind kind : Kind.values()) {
            ScalarArithmeticOperation op = new ScalarArithmeticOperation(kind, value);
            assertEquals(types.get(kind), OnnxIO.encodeType(op));
            output = new OnnxOperationLayer(op, List.of("x"), Map.of()).apply(output);
        }

        File file = directory.resolve("arithmetic.onnx").toFile();
        format.serialize(Graph.of(output), file);
        ModelProto model = ModelProto.parseFrom(Files.readAllBytes(file.toPath()));
        assertEquals(10, model.getIrVersion());
        Graph loaded = format.deserialize(file);

        for (int i = 0; i < Kind.values().length; i++) {
            OnnxOperationLayer layer = (OnnxOperationLayer) loaded.layers().get(i);
            assertEquals(new ScalarArithmeticOperation(Kind.values()[i], value), layer.operation());
            assertEquals(1, layer.inputNames().size());
            TensorProto parameter = parameter(model.getGraph(), model.getGraph().getNode(i));
            assertEquals(0, parameter.getDimsCount());
            assertEquals(DataType.FLOAT_VALUE, parameter.getDataType());
            assertEquals((float) value, parameter.getFloatData(0));
        }
    }

    @Test
    void onlyScalarRightOperandsUseTheScalarCodec() {
        NodeProto sub = NodeProto.newBuilder().setOpType("Sub").addInput("x").addInput("y").build();
        TensorProto scalar = TensorProto.newBuilder().setDataType(DataType.FLOAT_VALUE).addFloatData(2).build();
        assertInstanceOf(SubOperation.class, OnnxIO.decode(sub, Map.of("x", scalar)));
        assertInstanceOf(SubOperation.class, OnnxIO.decode(sub, Map.of("y", scalar.toBuilder().addDims(1).build())));
        assertInstanceOf(SubOperation.class, OnnxIO.decode(sub));
    }

    @Test
    void readsRawParametersAndDefaultsToKeepingTheReducedDimension() {
        NodeProto.Builder node = NodeProto.newBuilder().addInput("x").addInput("p");
        ByteBuffer data = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
        TensorProto axis = TensorProto.newBuilder().setDataType(DataType.INT64_VALUE).addDims(1)
            .setRawData(ByteString.copyFrom(data.putLong(-1).array())).build();
        NodeProto sum = node.setOpType("ReduceSum").build();
        assertEquals(new SumOperation(-1, true), OnnxIO.decode(sum, Map.of("p", axis)));
        assertThrows(IllegalArgumentException.class, () -> OnnxIO.decode(sum));
        TensorProto truncated = axis.toBuilder().clearRawData().build();
        assertThrows(IllegalArgumentException.class, () -> OnnxIO.decode(sum, Map.of("p", truncated)));
        TensorProto axes = axis.toBuilder().clearRawData().setDims(0, 2).addInt64Data(0).addInt64Data(1).build();
        assertThrows(IllegalArgumentException.class, () -> OnnxIO.decode(sum, Map.of("p", axes)));

        TensorProto exponent = TensorProto.newBuilder().setDataType(DataType.FLOAT_VALUE)
            .setRawData(ByteString.copyFrom(data.clear().putFloat(-0.5f).flip())).build();
        assertEquals(new ScalarPowOperation(-0.5), OnnxIO.decode(node.setOpType("Pow").build(), Map.of("p", exponent)));
        BroadcastOperation expand = (BroadcastOperation) OnnxIO.decode(node.setOpType("Expand").build(), Map.of("p", axes));
        assertArrayEquals(new int[] {0, 1}, expand.shape());
    }

    private static NodeProto find(GraphProto graph, String type) {
        return graph.getNodeList().stream().filter(node -> node.getOpType().equals(type)).findFirst().orElseThrow();
    }

    private static TensorProto parameter(GraphProto graph, NodeProto node) {
        assertEquals(2, node.getInputCount());
        return graph.getInitializerList().stream()
            .filter(tensor -> tensor.getName().equals(node.getInput(1)))
            .findFirst().orElseThrow();
    }
}
