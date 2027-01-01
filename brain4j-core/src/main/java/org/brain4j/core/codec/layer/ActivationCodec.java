package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.utility.Activate;
import org.brain4j.math.activation.impl.Linear;

/**
 * Codec for {@link Activate}.
 */
public class ActivationCodec implements JsonCodec<Activate> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "activation";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<Activate> targetClass() {
        return Activate.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(Activate activationLayer, ObjectNode out) {
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Activate parse(JsonNode in) {
        return new Activate(new Linear());
    }
}
