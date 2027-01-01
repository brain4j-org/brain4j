package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.Dropout;

/**
 * Codec for {@link Dropout}.
 */
public class DropoutCodec implements JsonCodec<Dropout> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "dropout";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<Dropout> targetClass() {
        return Dropout.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(Dropout dropoutLayer, ObjectNode out) {
        out.put("rate", dropoutLayer.config().dropoutRate());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Dropout parse(JsonNode in) {
        double rate = in.get("rate").asDouble();
        return new Dropout(rate);
    }
}
