package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.GraphConvLayer;

/**
 * Codec for {@link GraphConvLayer}.
 */
public class GraphConvCodec implements JsonCodec<GraphConvLayer> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "graph_conv";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<GraphConvLayer> targetClass() {
        return GraphConvLayer.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(GraphConvLayer layer, ObjectNode out) {
        out.put("dimension", layer.config().outDimension());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public GraphConvLayer parse(JsonNode in) {
        return new GraphConvLayer(in.get("dimension").asInt());
    }
}
