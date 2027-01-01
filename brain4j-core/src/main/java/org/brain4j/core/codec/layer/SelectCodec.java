package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.utility.SelectInput;

/**
 * Codec for {@link SelectInput}.
 */
public class SelectCodec implements JsonCodec<SelectInput> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "select";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<SelectInput> targetClass() {
        return SelectInput.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(SelectInput layer, ObjectNode out) {
        out.put("index", layer.config().index());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public SelectInput parse(JsonNode in) {
        int idx = in.get("index").asInt();
        return new SelectInput(idx);
    }
}
