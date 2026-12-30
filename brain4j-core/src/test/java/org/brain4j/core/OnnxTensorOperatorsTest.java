package org.brain4j.core;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import org.brain4j.core.importing.format.impl.OnnxFormat;
import org.brain4j.core.importing.onnx.ProtoOnnx.ModelProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto.DataType;
import org.brain4j.core.layer.Layer;
import org.brain4j.core.layer.impl.ConvLayer;
import org.brain4j.core.layer.impl.DropoutLayer;
import org.brain4j.core.layer.impl.LSTMLayer;
import org.brain4j.core.layer.impl.LiquidLayer;
import org.brain4j.core.layer.impl.MaxPoolLayer;
import org.brain4j.core.layer.impl.RMSNormLayer;
import org.brain4j.core.layer.impl.ScaleLayer;
import org.brain4j.core.layer.impl.transformer.EmbeddingLayer;
import org.brain4j.core.layer.impl.transformer.Transformer;
import org.brain4j.core.layer.impl.utility.ActivationLayer;
import org.brain4j.core.layer.impl.utility.SelectLayer;
import org.brain4j.core.model.ModelLayout;
import org.brain4j.core.model.impl.Graph;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.impl.ReLU;
import org.brain4j.math.activation.impl.Softmax;
import org.brain4j.math.commons.ScalarFunction;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.scaler.impl.MinMaxScaler;
import org.brain4j.math.scaler.impl.ZScoreScaler;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies ONNX operator wiring and inference before and after import.
 */
class OnnxTensorOperatorsTest {

    private final OnnxFormat format = new OnnxFormat();

    @TempDir
    Path directory;

    @Test
    void exportsSpatialGeometryInHeightWidthOrder() throws IOException {
        Graph cnn = model(Shape.of(2, 9, 10), new ConvLayer(3, 3, 2, 2, new ReLU()), new MaxPoolLayer(1, 2, 3));
        Tensor x = Tensors.zeros(1, 2, 9, 10);

        for (int i = 0; i < x.elements(); i++) {
            x.data()[i] = (i % 7) - 3;
        }

        ModelProto proto = verify(cnn, x);
        assertEquals(List.of(2L, 2L), attribute(node(proto, "Conv"), "strides"));
        assertEquals(List.of(2L, 3L), attribute(node(proto, "MaxPool"), "kernel_shape"));
        assertEquals(List.of(1L, 1L), attribute(node(proto, "MaxPool"), "strides"));
    }

    @Test
    void castsGatherIndicesAndPreservesRmsNormAndTemperature() throws IOException {
        Graph model = model(Shape.of(3), new EmbeddingLayer(8, 4), new RMSNormLayer(0.002),
            new ActivationLayer(new Softmax(2.5)));
        ModelProto proto = verify(model, Tensors.create(new int[] {1, 3}, 7, 1, 7));
        assertEquals(23, proto.getOpsetImport(0).getVersion());
        NodeProto cast = node(proto, "Cast");
        assertEquals(DataType.INT64_VALUE, cast.getAttribute(0).getI());
        assertEquals(cast.getOutput(0), node(proto, "Gather").getInput(1));
        assertEquals(0.002f, node(proto, "RMSNormalization").getAttribute(0).getF());
        assertEquals(node(proto, "Div").getOutput(0), node(proto, "Softmax").getInput(0));
    }

    @Test
    void tracesInferenceAndKeepsScalersConnectedToNewInputs() throws IOException {
        Graph model = model(Shape.of(4), new ScaleLayer(new MinMaxScaler(0, 1, -2, 2)),
            new DropoutLayer(0.5), new ScaleLayer(new ZScoreScaler(1, 2)));
        ModelProto proto = verify(model, Tensors.ones(1, 4), Tensors.create(new int[] {1, 4}, 1, 0, -2, 2));
        assertEquals(6, proto.getGraph().getNodeCount());
    }

    @Test
    void importsRecurrentConstantsAndTransformerShapeOperators() throws IOException {
        Tensor x = Tensors.create(new int[] {1, 3, 4}, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);

        for (Layer layer : List.of(new LSTMLayer(5, true), new LiquidLayer(5), new Transformer.Decoder(4, 2, 0.5))) {
            ModelProto proto = verify(model(Shape.of(3, 4), layer), x);
            assertEquals(5, node(proto, "Slice").getInputCount());

            if (layer instanceof Transformer.Decoder) {
                assertEquals(20, proto.getOpsetImport(0).getVersion());
                assertEquals(4, attribute(node(proto, "Transpose"), "perm").size());
            } else {
                assertEquals(2, node(proto, "Squeeze").getInputCount());
            }
        }
    }

    @Test
    void preservesTensorPowerFlipExtremaAndNamedMappings() throws IOException {
        Graph model = model(Shape.of(2, 3), new SelectLayer(0) {
            /**
             * {@inheritDoc}
             */
            @Override
            public Tensor[] forward(StatesCache cache, Tensor... inputs) {
                Tensor x = inputs[0];
                Tensor exp = Tensors.create(new int[] {1, 2, 3}, 1, 2, 3, 2, 1, 2);
                return tensors(x.pow(exp), x.flip(), x.min(), x.max(), x.sign(), x.softmax(2), x.map(ScalarFunction.SIN));
            }
        });

        ModelProto proto = verify(model, Tensors.create(new int[] {1, 2, 3}, -2, 1, 0, 3, -1, 2));
        List<String> types = proto.getGraph().getNodeList().stream().map(NodeProto::getOpType).toList();
        assertTrue(types.containsAll(List.of("Pow", "Slice", "ReduceMin", "ReduceMax", "Sign", "Div", "Softmax", "Sin")));
    }

    @Test
    void refusesToGuessTheMeaningOfAnonymousMappings() {
        Graph graph = model(Shape.of(2), new SelectLayer(0) {
            /**
             * {@inheritDoc}
             */
            @Override
            public Tensor[] forward(StatesCache cache, Tensor... inputs) {
                return tensors(inputs[0].map(x -> x * x, x -> 2 * x));
            }
        });

        assertThrows(IllegalArgumentException.class, () -> format.serialize(graph, directory.resolve("map.onnx").toFile()));
    }

    private Graph model(Shape shape, Layer... layers) {
        return ModelLayout.of(shape, layers).compile(735).graph();
    }

    private ModelProto verify(Graph graph, Tensor... samples) throws IOException {
        File file = directory.resolve("model.onnx").toFile();
        format.serialize(graph, file);
        Graph loaded = format.deserialize(file);
        assertEquals(1, loaded.input().size());

        for (Tensor sample : samples) {
            Tensor[] expected = graph.predict(new StatesCache(), sample.copy());
            Tensor[] actual = loaded.predict(new StatesCache(), sample.copy());
            assertEquals(expected.length, actual.length);

            for (int i = 0; i < expected.length; i++) {
                assertArrayEquals(expected[i].shape().dims(), actual[i].shape().dims());
                assertArrayEquals(expected[i].data(), actual[i].data(), 1e-5f);
            }
        }

        return ModelProto.parseFrom(Files.readAllBytes(file.toPath()));
    }

    private static NodeProto node(ModelProto model, String type) {
        return model.getGraph().getNodeList().stream().filter(n -> n.getOpType().equals(type)).findFirst().orElseThrow();
    }

    private static List<Long> attribute(NodeProto node, String name) {
        return node.getAttributeList().stream().filter(attr -> attr.getName().equals(name)).findFirst().orElseThrow().getIntsList();
    }
}
