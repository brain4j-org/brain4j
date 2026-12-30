package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.ConvLayer;
import org.brain4j.math.activation.impl.Linear;

/**
 * Codec for {@link ConvLayer}.
 */
public class ConvCodec implements JsonCodec<ConvLayer> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "conv_2d";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<ConvLayer> targetClass() {
        return ConvLayer.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(ConvLayer conv, ObjectNode out) {
        out.put("filters", conv.config().filters());
        out.put("channels", conv.channels());
        out.put("kernel_width", conv.config().kernelWidth());
        out.put("kernel_height", conv.config().kernelHeight());
        out.put("padding", conv.config().padding());
        out.put("stride", conv.config().stride());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public ConvLayer parse(JsonNode in) {
        int filters = in.get("filters").asInt();
        int kernelWidth = in.get("kernel_width").asInt();
        int kernelHeight = in.get("kernel_height").asInt();
        int stride = in.path("stride").asInt(1);
        int padding = in.path("padding").asInt(0);

        return new ConvLayer(filters, kernelWidth, kernelHeight, stride, padding, new Linear());
    }
}
