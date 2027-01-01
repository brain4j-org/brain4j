package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.Concat;

/**
 * Codec for {@link Concat}.
 */
public class ConcatCodec implements JsonCodec<Concat> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "concat";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<Concat> targetClass() {
        return Concat.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(Concat concatLayer, ObjectNode out) {
        out.put("dimension", concatLayer.config().dimension());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Concat parse(JsonNode in) {
        int dim = in.get("dimension").asInt();
        return new Concat(dim);
    }
}
