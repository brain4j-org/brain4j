package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.MambaLayer;

public class MambaCodec implements JsonCodec<MambaLayer> {

    @Override
    public String type() {
        return "mamba";
    }

    @Override
    public Class<MambaLayer> targetClass() {
        return MambaLayer.class;
    }

    @Override
    public void write(MambaLayer layer, ObjectNode out) {
        var config = layer.config();
        out.put("version", config.version());
        out.put("state_size", config.stateSize());
        out.put("expand", config.expand());
        out.put("head_dim", config.headDim());
        out.put("conv_width", config.convWidth());
        out.put("mimo_rank", config.mimoRank());
    }

    @Override
    public MambaLayer parse(JsonNode in) {
        return new MambaLayer(new MambaLayer.Config(integer(in, "version"), integer(in, "state_size"),
            integer(in, "expand"), integer(in, "head_dim"), integer(in, "conv_width"), integer(in, "mimo_rank")));
    }

    private static int integer(JsonNode in, String field) {
        var value = in.required(field);
        if (!value.isIntegralNumber() || !value.canConvertToInt()) {
            throw new IllegalArgumentException("Mamba field '" + field + "' must be a 32-bit integer");
        }
        return value.intValue();
    }
}
