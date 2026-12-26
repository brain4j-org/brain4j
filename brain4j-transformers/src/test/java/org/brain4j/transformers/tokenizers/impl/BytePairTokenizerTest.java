package org.brain4j.transformers.tokenizers.impl;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Verifies whitespace decoding for GPT-2 byte-level vocabularies.
 */
class BytePairTokenizerTest {

    @Test
    void indexesSparseWordPieceIds(@TempDir Path directory) throws IOException {
        Path file = directory.resolve("tokenizer.json");
        Files.writeString(file, """
            {"model":{"vocab":{"hello":42}}}
            """);
        BertPreTokenizer tokenizer = new BertPreTokenizer();
        tokenizer.load(file.toFile());
        assertEquals("hello", tokenizer.decode(42));
        assertEquals("<|unk|>", tokenizer.decode(0));
    }

    @Test
    void decodesWhitespaceOnlyForByteLevelModels(@TempDir Path directory) throws IOException {
        Path file = directory.resolve("tokenizer.json");
        BytePairTokenizer tokenizer = new BytePairTokenizer();
        String config = """
            {
                "decoder": {"type": "%s"},
                "model": {"vocab": {"ĊĊ": 0, "ĉĠhelločĊ": 1}}
            }
            """;

        Files.writeString(file, config.formatted("ByteLevel"));
        tokenizer.load(file.toFile());
        assertEquals("\n\n", tokenizer.decode(0));
        assertEquals("\t hello\r\n", tokenizer.decode(1));

        Files.writeString(file, config.formatted("BPE"));
        tokenizer.load(file.toFile());
        assertEquals("ĊĊ", tokenizer.decode(0));
        tokenizer.clearEncodings();
        assertEquals("<|unk|>", tokenizer.decode(0));
    }
}
