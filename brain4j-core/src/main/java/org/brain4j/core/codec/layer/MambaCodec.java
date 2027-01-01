package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.mamba.Mamba1;
import org.brain4j.core.layer.impl.mamba.Mamba2;
import org.brain4j.core.layer.impl.mamba.Mamba3;
import org.brain4j.core.layer.impl.mamba.MambaLayer;
import org.brain4j.core.layer.impl.mamba.MambaLayer.Config;

/**
 * Reads and writes the shared {@code mamba} checkpoint configuration.
 * The stored {@code version} selects {@link Mamba1}, {@link Mamba2} or {@link Mamba3}.
 */
public class MambaCodec implements JsonCodec<MambaLayer> {

    private static final String VERSION = "version";
    private static final String STATE_SIZE = "state_size";
    private static final String EXPAND = "expand";
    private static final String HEAD_DIM = "head_dim";
    private static final String CONV_WIDTH = "conv_width";
    private static final String MIMO_RANK = "mimo_rank";

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "mamba";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<MambaLayer> targetClass() {
        return MambaLayer.class;
    }

    /**
     * Writes the variant and dimensions needed to rebuild the layer.
     *
     * @param layer mixer to describe
     * @param out destination configuration object
     */
    @Override
    public void write(MambaLayer layer, ObjectNode out) {
        Config config = layer.config();
        out.put(VERSION, config.version());
        out.put(STATE_SIZE, config.stateSize());
        out.put(EXPAND, config.expand());
        out.put(HEAD_DIM, config.headDim());
        out.put(CONV_WIDTH, config.convWidth());
        out.put(MIMO_RANK, config.mimoRank());
    }

    /**
     * Reconstructs an unbuilt mixer from its checkpoint configuration.
     *
     * @param in configuration with the version and dimension fields
     * @return the configured Mamba subtype
     * @throws IllegalArgumentException if the configuration is incomplete, invalid or uses an unknown version
     */
    @Override
    public MambaLayer parse(JsonNode in) {
        int version = readInt(in, VERSION);

        Config config = new Config(
                version,
                readInt(in, STATE_SIZE),
                readInt(in, EXPAND),
                readInt(in, HEAD_DIM),
                readInt(in, CONV_WIDTH),
                readInt(in, MIMO_RANK)
        );

        return switch (version) {
            case 1 -> new Mamba1(config);
            case 2 -> new Mamba2(config);
            case 3 -> new Mamba3(config);
            default -> throw new IllegalArgumentException("Unsupported Mamba version " + version);
        };
    }

    private static int readInt(JsonNode in, String field) {
        JsonNode value = in.required(field);

        if (!value.isIntegralNumber() || !value.canConvertToInt()) {
            throw new IllegalArgumentException("Mamba field '" + field + "' must be a 32-bit integer");
        }

        return value.intValue();
    }
}
