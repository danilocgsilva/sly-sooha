## Chat by Claude AI

## Question

Can I split the same AI answer processing through several computers? I am thinking to create an Ollama like api, but that can use several computers at once to answer the same question, in case of needing to have more ram available in a single computer. My idea is, for questions that need larger models or long context, I can spread the ram usage through several computers to the same question.

## Answer

Yes, this is called distributed inference, and some existing tools already do it. I'll check their current state before recommending one.

**Yes, you can.** It's called *distributed inference*. The model's layers are divided between machines, so computer A runs the first set and passes the intermediate results to computer B, which runs the next. The KV cache (the memory that grows with context length) is split along with the layers, so this helps with **both larger models and longer context**.

The main catch is that **you gain memory, not necessarily speed**. With layer splitting, the machines mostly take turns, and the network adds delay. It will usually be slower than one big machine, but much faster than swapping to disk, or possible where it otherwise wouldn't be.

You don't need to write the inference engine yourself:

- **llama.cpp RPC** is where I'd start. You run `rpc-server` on the helper machines and point `llama-server` on the main one at them. By default it splits weights and KV cache across devices according to their available memory.
- **exo** already offers an Ollama-compatible API, so it may be close to what you want. It's strongest on Macs, and its README says it runs only on CPU on Linux for now, so check the latest version for your hardware.

A basic llama.cpp setup looks like this, with both programs built with `-DGGML_RPC=ON`:

```bash
# On each helper machine
rpc-server -H 0.0.0.0 -p 50052

# On the main machine
llama-server -m model.gguf -c 32768 -ngl 99 \
  --rpc 192.168.1.11:50052,192.168.1.12:50052
```

Your project could then be a **smart layer on top**: an API that receives each request, estimates the memory needed for the model plus context, and picks one machine or a cluster. Small requests stay fast on a single computer, and only big ones pay the network cost. Loading a large model takes a while, so keep a few fixed configurations running or cached rather than rebuilding the cluster per question.

Some practical advice:

- Use wired Ethernet, ideally 2.5 to 10 Gbps, rather than Wi-Fi.
- Run the same llama.cpp version on every machine.
- Keep the RPC ports on a trusted private network, since they aren't designed to be exposed to untrusted users.

What machines do you have (RAM, GPUs, operating system)? With that I can estimate which models and context sizes would fit.

