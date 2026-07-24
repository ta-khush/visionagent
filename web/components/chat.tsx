"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { streamChat, type ChatMessage, type Source } from "@/lib/stream";

const SUGGESTIONS = [
  "Survey the current state of vision-language-action models for manipulation",
  "Compare reinforcement learning vs imitation learning for dexterous hands",
  "What are the leading approaches to sim2real transfer in legged locomotion?",
  "Which humanoid robots have published credible benchmark results this year?",
];

export default function Chat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({
      top: scrollRef.current.scrollHeight,
      behavior: "smooth",
    });
  }, [messages, status]);

  const send = useCallback(
    async (text: string) => {
      const question = text.trim();
      if (!question || streaming) return;

      const history = [...messages, { role: "user" as const, content: question }];
      setMessages([...history, { role: "assistant", content: "" }]);
      setInput("");
      setStreaming(true);
      setStatus("Thinking");

      const controller = new AbortController();
      abortRef.current = controller;

      let content = "";
      let sources: Source[] = [];
      const commit = () =>
        setMessages([
          ...history,
          { role: "assistant" as const, content, sources },
        ]);

      try {
        const payload = history.map(({ role, content }) => ({ role, content }));
        for await (const event of streamChat(payload, controller.signal)) {
          if (event.type === "delta") {
            content += event.text;
            setStatus(null);
            commit();
          } else if (event.type === "status") {
            setStatus(event.message);
          } else if (event.type === "sources") {
            sources = event.sources;
            commit();
          } else if (event.type === "error") {
            content += `\n\n> ⚠️ ${event.message}`;
            commit();
          }
        }
      } catch (err) {
        if (!(err instanceof DOMException && err.name === "AbortError")) {
          content +=
            "\n\n> ⚠️ Could not reach the agent. Check that the API is running and try again.";
          commit();
        }
      } finally {
        setStreaming(false);
        setStatus(null);
        abortRef.current = null;
        textareaRef.current?.focus();
      }
    },
    [messages, streaming],
  );

  const stop = () => abortRef.current?.abort();

  return (
    <div className="flex h-dvh flex-col">
      <header className="flex items-center gap-3 border-b border-line bg-panel/60 px-5 py-3 backdrop-blur">
        <span className="flex size-8 items-center justify-center rounded-lg bg-accent/15 text-accent">
          <BotIcon />
        </span>
        <div>
          <h1 className="text-sm font-semibold tracking-tight">
            Robotics Research Agent
          </h1>
          <p className="text-xs text-ink-dim">
            arXiv · Semantic Scholar · live web — synthesized with citations
          </p>
        </div>
      </header>

      <div ref={scrollRef} className="flex-1 overflow-y-auto">
        <div className="mx-auto w-full max-w-3xl px-4 py-6">
          {messages.length === 0 ? (
            <EmptyState onPick={send} />
          ) : (
            <div className="space-y-6">
              {messages.map((m, i) => (
                <Message
                  key={i}
                  message={m}
                  pending={
                    streaming && i === messages.length - 1 && !m.content
                  }
                  status={
                    streaming && i === messages.length - 1 ? status : null
                  }
                />
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="border-t border-line bg-panel/60 backdrop-blur">
        <form
          className="mx-auto flex w-full max-w-3xl items-end gap-2 px-4 py-3"
          onSubmit={(e) => {
            e.preventDefault();
            send(input);
          }}
        >
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send(input);
              }
            }}
            rows={Math.min(6, Math.max(1, input.split("\n").length))}
            placeholder="Ask about robotics research…"
            className="max-h-40 flex-1 resize-none rounded-xl border border-line bg-panel-2 px-4 py-3 text-sm outline-none placeholder:text-ink-dim focus:border-accent/60"
          />
          {streaming ? (
            <button
              type="button"
              onClick={stop}
              className="flex h-11 items-center gap-2 rounded-xl border border-line bg-panel-2 px-4 text-sm text-ink-dim transition hover:border-accent/60 hover:text-ink"
            >
              <span className="size-2.5 rounded-[3px] bg-accent" /> Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              className="flex h-11 items-center rounded-xl bg-accent px-4 text-sm font-medium text-black transition hover:bg-accent-soft disabled:opacity-40"
            >
              Send
            </button>
          )}
        </form>
        <p className="pb-2 text-center text-[11px] text-ink-dim">
          Answers are synthesized from live sources — verify critical claims
          against the linked papers.
        </p>
      </div>
    </div>
  );
}

function Message({
  message,
  pending,
  status,
}: {
  message: ChatMessage;
  pending: boolean;
  status: string | null;
}) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-accent/15 px-4 py-2.5 text-sm">
          {message.content}
        </div>
      </div>
    );
  }
  return (
    <div className="flex gap-3">
      <span className="mt-1 flex size-7 shrink-0 items-center justify-center rounded-lg bg-accent/15 text-accent">
        <BotIcon small />
      </span>
      <div className="min-w-0 flex-1">
        {status && (
          <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-line bg-panel-2 px-3 py-1 text-xs text-ink-dim">
            <span className="flex gap-1">
              <span className="thinking-dot size-1 rounded-full bg-accent" />
              <span className="thinking-dot size-1 rounded-full bg-accent" />
              <span className="thinking-dot size-1 rounded-full bg-accent" />
            </span>
            {status}…
          </div>
        )}
        {message.content && (
          <div className="prose-msg">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>
              {message.content}
            </ReactMarkdown>
          </div>
        )}
        {pending && !status && (
          <span className="flex gap-1 py-2">
            <span className="thinking-dot size-1.5 rounded-full bg-accent" />
            <span className="thinking-dot size-1.5 rounded-full bg-accent" />
            <span className="thinking-dot size-1.5 rounded-full bg-accent" />
          </span>
        )}
        {message.sources && message.sources.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-1.5">
            {message.sources.map((s, i) => (
              <a
                key={s.url}
                href={s.url}
                target="_blank"
                rel="noopener noreferrer"
                title={s.title}
                className="inline-flex max-w-64 items-center gap-1.5 truncate rounded-full border border-line bg-panel-2 px-2.5 py-1 text-[11px] text-ink-dim transition hover:border-accent/60 hover:text-ink"
              >
                <span className="text-accent">{i + 1}</span>
                <span className="truncate">{s.title}</span>
              </a>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function EmptyState({ onPick }: { onPick: (q: string) => void }) {
  return (
    <div className="flex flex-col items-center gap-8 pt-16 text-center">
      <span className="flex size-14 items-center justify-center rounded-2xl bg-accent/15 text-accent">
        <BotIcon large />
      </span>
      <div>
        <h2 className="text-xl font-semibold tracking-tight">
          Your robotics research guru
        </h2>
        <p className="mx-auto mt-2 max-w-md text-sm text-ink-dim">
          Ask a research question. The agent searches arXiv, Semantic Scholar,
          and the live web, then synthesizes an answer with citations.
        </p>
      </div>
      <div className="grid w-full max-w-xl gap-2 sm:grid-cols-2">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            onClick={() => onPick(s)}
            className="rounded-xl border border-line bg-panel px-4 py-3 text-left text-sm text-ink-dim transition hover:border-accent/60 hover:text-ink"
          >
            {s}
          </button>
        ))}
      </div>
    </div>
  );
}

function BotIcon({ small, large }: { small?: boolean; large?: boolean }) {
  const size = large ? 28 : small ? 15 : 18;
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <rect x="4" y="8" width="16" height="11" rx="2.5" />
      <path d="M12 8V4.5" />
      <circle cx="12" cy="3.5" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="9" cy="13" r="1.1" fill="currentColor" stroke="none" />
      <circle cx="15" cy="13" r="1.1" fill="currentColor" stroke="none" />
      <path d="M9.5 16.5h5" />
    </svg>
  );
}
