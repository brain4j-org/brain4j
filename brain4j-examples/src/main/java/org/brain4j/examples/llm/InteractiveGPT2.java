package org.brain4j.examples.llm;

import java.util.List;
import java.util.Scanner;

import org.brain4j.examples.ExampleDevice;
import org.brain4j.transformers.LLMs;
import org.brain4j.transformers.core.model.LanguageModel;
import org.brain4j.transformers.core.model.SamplingConfig;
import org.brain4j.transformers.tokenizers.model.Tokenizer;

/**
 * Streams independent GPT-2 text completions and reports throughput per prompt.
 */
public class InteractiveGPT2 {

    private static final String MODEL_ID = "openai-community/gpt2";
    private static final int CONTEXT_SIZE = 1024;
    private static final int MAX_NEW_TOKENS = 64;

    /**
     * Runs the example on the CPU or on the first GPU with {@code --gpu}.
     *
     * @throws Exception if the model cannot be loaded
     */
    public static void main(String[] args) throws Exception {
        try (ExampleDevice target = ExampleDevice.open(args)) {
            LanguageModel model = LLMs.loadModel(MODEL_ID, target.device());
            readPrompts(model, new Scanner(System.in));
        }
    }

    private static void readPrompts(LanguageModel model, Scanner input) {
        System.out.println("Enter the beginning of a sentence. Each line starts a new completion.");
        System.out.println("Type /exit to quit.");

        while (true) {
            System.out.print(">>> ");
            System.out.flush();

            if (!input.hasNextLine()) {
                System.out.println();
                return;
            }

            String prompt = input.nextLine().strip();

            if (prompt.equals("/exit")) {
                return;
            }

            if (!prompt.isEmpty()) {
                complete(model, prompt);
            }
        }
    }

    private static void complete(LanguageModel model, String prompt) {
        Tokenizer tokenizer = model.tokenizer();
        List<String> tokens = tokenizer.splitTokens(prompt);
        int remaining = CONTEXT_SIZE - tokens.size();

        if (remaining <= 0) {
            System.out.printf("Please use fewer than %d prompt tokens.%n", CONTEXT_SIZE);
            return;
        }

        if (!tokenizer.vocab().keySet().containsAll(tokens)) {
            System.out.println("The tokenizer could not encode this prompt. Try plain English text.");
            return;
        }

        SamplingConfig config = SamplingConfig.builder()
            .maxLength(Math.min(MAX_NEW_TOKENS, remaining))
            .setTemperature(0.0)
            .build();

        String endToken = tokenizer.decode(tokenizer.eosTokenId());
        int[] generated = {0};
        System.out.print(prompt);
        long start = System.nanoTime();

        model.chat(prompt, config, token -> {
            generated[0]++;

            if (!token.equals(endToken)) {
                System.out.print(token);
                System.out.flush();
            }
        });

        double seconds = (System.nanoTime() - start) / 1e9;
        String unit = generated[0] == 1 ? "token" : "tokens";
        System.out.printf("%n%d %s in %.3f s (%.2f tokens/s)%n%n",
            generated[0], unit, seconds, generated[0] / seconds);
    }
}
