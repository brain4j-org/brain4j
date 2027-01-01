package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.transformer.PositionalEncoding;

/**
 * Codec for {@link PositionalEncoding}.
 */
public class PosEncodeCodec implements JsonCodec<PositionalEncoding> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "pos_encode";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<PositionalEncoding> targetClass() {
        return PositionalEncoding.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(PositionalEncoding layer, ObjectNode out) {
        out.put("length", layer.config().length());
        out.put("dimension", layer.config().dimension());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public PositionalEncoding parse(JsonNode in) {
        int length = in.get("length").asInt();
        int dim = in.get("dimension").asInt();
        return new PositionalEncoding(length, dim);
    }
}
