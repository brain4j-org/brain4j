package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.Dense;

/**
 * Codec for {@link Dense}.
 */
public class DenseCodec implements JsonCodec<Dense> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "dense";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<Dense> targetClass() {
        return Dense.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(Dense denseLayer, ObjectNode out) {
        out.put("dimension", denseLayer.config().outDimension());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Dense parse(JsonNode in) {
        int dim = in.get("dimension").asInt();
        return new Dense(dim);
    }
}
