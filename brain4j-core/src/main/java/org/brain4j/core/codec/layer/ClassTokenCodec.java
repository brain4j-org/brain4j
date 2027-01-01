package org.brain4j.core.codec.layer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.codec.JsonCodec;
import org.brain4j.core.layer.impl.transformer.ClassTokenLayer;

/**
 * Codec for {@link ClassTokenLayer}.
 */
public final class ClassTokenCodec implements JsonCodec<ClassTokenLayer> {

    @Override
    public String type() {
        return "class_token";
    }

    @Override
    public Class<ClassTokenLayer> targetClass() {
        return ClassTokenLayer.class;
    }

    @Override
    public void write(ClassTokenLayer layer, ObjectNode out) {
    }

    @Override
    public ClassTokenLayer parse(JsonNode in) {
        return new ClassTokenLayer();
    }
}
