package org.brain4j.examples.llm;

import java.util.Scanner;

import org.brain4j.core.Brain4J;
import org.brain4j.transformers.LLMs;
import org.brain4j.transformers.core.model.LanguageModel;
import org.brain4j.transformers.core.model.SamplingConfig;

/**
 * Streams GPT-2 completions and reports throughput for each prompt.
 */
public class InteractiveGPT2 {

    /**
     * Starts the interactive session.
     *
     * @throws Exception if loading the model fails
     */
    public static void main(String[] args) throws Exception {
        new InteractiveGPT2().start();
    }

    /**
     * Reads prompts until the user enters {@code /exit}.
     *
     * @throws Exception if loading the model fails
     */
    public void start() throws Exception {
        LanguageModel languageModel = LLMs.loadModel("openai-community/gpt2-large", Brain4J.firstDevice().orElse(null));
        Scanner scanner = new Scanner(System.in);

        while (true) {
            System.out.print(">>> ");
            String prompt = scanner.nextLine();

            if (prompt.equals("/exit")) {
                break;
            }

            int length = 32;

            SamplingConfig config = SamplingConfig.builder()
                .maxLength(length)
                .setTemperature(0.0)
                .build();

            int[] generated = {0};
            long start = System.nanoTime();

            languageModel.chat(prompt, config, token -> {
                generated[0]++;
                System.out.print(token);
            });

            double seconds = (System.nanoTime() - start) / 1e9;
            System.out.println();
            System.out.printf("%d tokens in %.3f s (%.2f tokens/s)%n", generated[0], seconds, generated[0] / seconds);
        }
    }
}
