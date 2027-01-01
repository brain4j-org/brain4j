package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.utility.Select;

/**
 * Codec for {@link Select}.
 */
public class SelectCodec implements JsonCodec<Select> {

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
    public Class<Select> targetClass() {
        return Select.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(Select layer, ObjectNode out) {
        out.put("index", layer.config().index());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Select parse(JsonNode in) {
        int idx = in.get("index").asInt();
        return new Select(idx);
    }
}
