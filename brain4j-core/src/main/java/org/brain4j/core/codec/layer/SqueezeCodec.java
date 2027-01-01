package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.utility.Squeeze;

/**
 * Codec for {@link Squeeze}.
 */
public class SqueezeCodec implements JsonCodec<Squeeze> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "squeeze";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<Squeeze> targetClass() {
        return Squeeze.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(Squeeze layer, ObjectNode out) {
        out.put("dimension", layer.config().dimension());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Squeeze parse(JsonNode in) {
        int dim = in.get("dimension").asInt();
        return new Squeeze(dim);
    }
}
