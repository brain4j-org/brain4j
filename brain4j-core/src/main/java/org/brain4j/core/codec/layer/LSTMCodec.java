package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.LSTM;

/**
 * Codec for {@link LSTM}.
 */
public class LSTMCodec implements JsonCodec<LSTM> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "lstm";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<LSTM> targetClass() {
        return LSTM.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(LSTM lstmLayer, ObjectNode out) {
        out.put("hidden_dimension", lstmLayer.config().hiddenDimension());
        out.put("return_sequences", lstmLayer.config().returnSequences());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public LSTM parse(JsonNode in) {
        int hiddenDimension = in.get("hidden_dimension").asInt();
        boolean returnSequences = in.get("return_sequences").asBoolean();
        return new LSTM(hiddenDimension, returnSequences);
    }
}
