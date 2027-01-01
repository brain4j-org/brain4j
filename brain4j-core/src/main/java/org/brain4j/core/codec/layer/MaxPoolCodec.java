package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.MaxPool2D;

/**
 * Codec for {@link MaxPool2D}.
 */
public class MaxPoolCodec implements JsonCodec<MaxPool2D> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "max_pool";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<MaxPool2D> targetClass() {
        return MaxPool2D.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(MaxPool2D layer, ObjectNode out) {
        out.put("stride", layer.config().stride());
        out.put("window_height", layer.config().windowHeight());
        out.put("window_width", layer.config().windowWidth());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public MaxPool2D parse(JsonNode in) {
        int stride = in.get("stride").asInt();
        int wh = in.get("window_height").asInt();
        int ww = in.get("window_width").asInt();

        return new MaxPool2D(stride, wh, ww);
    }
}
