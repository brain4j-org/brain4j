package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.GraphConv;

/**
 * Codec for {@link GraphConv}.
 */
public class GraphConvCodec implements JsonCodec<GraphConv> {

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
    public Class<GraphConv> targetClass() {
        return GraphConv.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(GraphConv layer, ObjectNode out) {
        out.put("dimension", layer.config().outDimension());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public GraphConv parse(JsonNode in) {
        return new GraphConv(in.get("dimension").asInt());
    }
}
