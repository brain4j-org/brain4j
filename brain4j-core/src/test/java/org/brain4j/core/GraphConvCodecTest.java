package org.brain4j.core;

import java.util.List;

import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.importing.format.impl.BrainFormat;
import org.brain4j.core.importing.io.LayerIO;
import org.brain4j.core.layer.impl.GraphConvLayer;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.impl.ReLU;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;

class GraphConvCodecTest {

    @Test
    void roundTripsConfigAndUsesRestoredActivation() {
        GraphConvLayer original = new GraphConvLayer(2, new ReLU());
        ObjectNode node = BrainFormat.MAPPER.createObjectNode();
        LayerIO.write(original, node);

        assertEquals("graph_conv", node.path("type").asText());
        assertEquals(2, node.path("config").path("dimension").asInt());

        GraphConvLayer restored = assertInstanceOf(GraphConvLayer.class, LayerIO.parse(node));
        assertEquals(2, restored.config().outDimension());
        assertInstanceOf(ReLU.class, restored.activation());
        assertInstanceOf(ReLU.class, restored.config().activation());
        assertInstanceOf(ReLU.class, restored.copy().activation());

        List<Shape> shapes = List.of(Shape.of(2, 1), Shape.of(2, 2));
        original.build(shapes);
        restored.build(shapes);

        for (GraphConvLayer layer : List.of(original, restored)) {
            layer.param("weights").set(-1, 0, 0).set(2, 0, 1);
            layer.param("bias").set(0.1, 0).set(-0.2, 1);
        }

        Tensor features = Tensors.create(new int[] {1, 2, 1}, -2, 3);
        Tensor adjacency = Tensors.create(new int[] {1, 2, 2}, 0, 0.25f, 0.25f, 0);
        Tensor[] expected = original.forward(null, features, adjacency);
        Tensor[] actual = restored.forward(null, features, adjacency);

        assertArrayEquals(expected[0].data(), actual[0].data(), 0.0f);
        assertArrayEquals(expected[1].data(), actual[1].data(), 0.0f);
    }
}
