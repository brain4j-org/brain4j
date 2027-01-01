package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.LayerNorm;

/**
 * Codec for {@link LayerNorm}.
 */
public class NormCodec implements JsonCodec<LayerNorm> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "norm";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<LayerNorm> targetClass() {
        return LayerNorm.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(LayerNorm normLayer, ObjectNode out) {
        out.put("epsilon", normLayer.config().epsilon());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public LayerNorm parse(JsonNode in) {
        double epsilon = in.get("epsilon").asDouble();
        return new LayerNorm(epsilon);
    }
}
