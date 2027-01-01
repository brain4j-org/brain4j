package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.LTC;

/**
 * Codec for {@link LTC}.
 */
public class LiquidCodec implements JsonCodec<LTC> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "liquid";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<LTC> targetClass() {
        return LTC.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(LTC layer, ObjectNode out) {
        LTC.Config config = layer.config();
        out.put("dimension", config.hiddenDimension());
        out.put("solver_steps", config.solverSteps());
        out.put("tau_min", config.tauMin());
        out.put("return_sequences", config.returnSequences());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public LTC parse(JsonNode in) {
        return new LTC(
            in.get("dimension").asInt(),
            in.get("solver_steps").asInt(),
            in.get("tau_min").asDouble(),
            in.get("return_sequences").asBoolean()
        );
    }
}
