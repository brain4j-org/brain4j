package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.transformer.ClassToken;

/**
 * Codec for {@link ClassToken}.
 */
public final class ClassTokenCodec implements JsonCodec<ClassToken> {

    @Override
    public String type() {
        return "class_token";
    }

    @Override
    public Class<ClassToken> targetClass() {
        return ClassToken.class;
    }

    @Override
    public void write(ClassToken layer, ObjectNode out) {
    }

    @Override
    public ClassToken parse(JsonNode in) {
        return new ClassToken();
    }
}
