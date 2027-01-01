package org.brain4j.core.codec.weightinit;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.math.weightsinit.impl.UniformFanInInit;

/**
 * Codec for {@link UniformFanInInit}.
 */
public final class UniformFanInInitCodec implements JsonCodec<UniformFanInInit> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "uniform_fan_in";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<UniformFanInInit> targetClass() {
        return UniformFanInInit.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(UniformFanInInit initializer, ObjectNode out) {
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public UniformFanInInit parse(JsonNode in) {
        return new UniformFanInInit();
    }
}
