package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.transformer.Embedding;

/**
 * Codec for {@link Embedding}.
 */
public class EmbeddingCodec implements JsonCodec<Embedding> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "embedding";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<Embedding> targetClass() {
        return Embedding.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void write(Embedding layer, ObjectNode out) {
        out.put("vocab_size", layer.config().vocabSize());
        out.put("embedding_dim", layer.config().embeddingDim());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Embedding parse(JsonNode in) {
        int vocab = in.get("vocab_size").asInt();
        int dim = in.get("embedding_dim").asInt();

        return new Embedding(vocab, dim);
    }
}
