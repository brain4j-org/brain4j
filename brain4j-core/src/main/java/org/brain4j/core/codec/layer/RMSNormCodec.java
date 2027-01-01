package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.RMSNorm;

/**
 * Codec for {@link RMSNorm}.
 */
public class RMSNormCodec implements JsonCodec<RMSNorm> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "rms_norm";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<RMSNorm> targetClass() {
        return RMSNorm.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(RMSNorm layer, ObjectNode out) {
        out.put("epsilon", layer.config().epsilon());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public RMSNorm parse(JsonNode in) {
        double eps = in.get("epsilon").asDouble();
        return new RMSNorm(eps);
    }
}
