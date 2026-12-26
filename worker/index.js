// Cloudflare Worker + Durable Object that runs the ChatMuse container.
// All requests are routed to one container instance so uploaded PDFs and the
// ChromaDB index stay available across requests.

const PORT = 8080;
const INACTIVITY_TIMEOUT_MS = 10 * 60 * 1000;

export class ChatMuseContainer extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.starting = undefined;
    this.monitoring = undefined;
    const container = ctx.container;
    if (container?.running) {
      void ctx.blockConcurrencyWhile(() =>
        container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS),
      );
      this.observeExit();
    }
  }

  async fetch(request) {
    this.starting ??= this.startAndWaitForPort().finally(() => {
      this.starting = undefined;
    });
    await this.starting;

    const url = new URL(request.url);
    url.protocol = "http:";
    url.host = "container";
    const forwarded = new Request(url, request);
    forwarded.headers.delete("host");
    return this.ctx.container.getTcpPort(PORT).fetch(forwarded);
  }

  async startAndWaitForPort() {
    const container = this.ctx.container;
    if (!container.running) {
      container.start({
        image: container.images.base,
        instance: "standard-1",
        // ChatMuse calls the Groq API from inside the container.
        enableInternet: true,
        env: {
          GROQ_API_KEY: this.env.GROQ_API_KEY || "",
          EMBEDDING_BACKEND: "auto",
          GROQ_MODEL: "qwen/qwen3.8-27b",
          MAX_UPLOAD_MB: "20",
        },
      });
    }
    this.observeExit();
    await container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS);

    const port = container.getTcpPort(PORT);
    for (let attempt = 0; attempt < 100; attempt++) {
      try {
        const response = await port.fetch("http://container/health", {
          signal: AbortSignal.timeout(1000),
        });
        await response.body?.cancel();
        if (response.ok) return;
      } catch {
        // Server not listening yet; retry the readiness probe.
      }
      await scheduler.wait(200);
    }
    throw new Error("ChatMuse container did not become ready on port 8080");
  }

  observeExit() {
    if (this.monitoring) return;
    this.monitoring = this.ctx.container
      .monitor()
      .then(() => console.log("ChatMuse container exited"))
      .catch((error) => console.error("ChatMuse container failed:", error))
      .finally(() => {
        this.monitoring = undefined;
      });
    this.ctx.waitUntil(this.monitoring);
  }
}

export default {
  async fetch(request, env) {
    return env.CHATMUSE_CONTAINER.getByName("chatmuse-app").fetch(request);
  },
};
