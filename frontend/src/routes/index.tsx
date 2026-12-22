import { useCallback, useEffect, useState, type FormEvent } from "react";
import { createFileRoute } from "@tanstack/react-router";
import {
  AlertCircle,
  Check,
  ChevronDown,
  CircleHelp,
  Clock3,
  LoaderCircle,
  MessageSquareText,
  Scale,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  Wifi,
  WifiOff,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  disclaimer?: string;
};

type ConnectionState = "idle" | "checking" | "connected" | "error";

const DEFAULT_API_URL = "http://127.0.0.1:8000";
const SUGGESTIONS = [
  "ما شروط انعقاد العقد في القانون المدني؟",
  "متى يكون التعويض مستحقًا عن الضرر؟",
  "ما الفرق بين الفسخ والبطلان؟",
];

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "المساعد القانوني المصري | أسئلة القانون المدني" },
      {
        name: "description",
        content: "واجهة عربية للمساعدة في البحث عن إجابات مستندة إلى نصوص القانون المدني المصري.",
      },
      { property: "og:title", content: "المساعد القانوني المصري" },
      {
        property: "og:description",
        content: "اسأل عن القانون المدني المصري واستكشف النصوص القانونية ذات الصلة.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary" },
    ],
  }),
  component: LegalAssistant,
});

function LegalAssistant() {
  const [apiUrl, setApiUrl] = useState(DEFAULT_API_URL);
  const [connection, setConnection] = useState<ConnectionState>("idle");
  const [connectionMessage, setConnectionMessage] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState("");
  const [isSending, setIsSending] = useState(false);

  const cleanApiUrl = apiUrl.trim().replace(/\/+$/, "");

  const checkConnection = useCallback(
    async (showChecking = true) => {
      if (!cleanApiUrl) {
        setConnection("error");
        setConnectionMessage("أدخل عنوان الخدمة أولًا.");
        return;
      }

      if (showChecking) {
        setConnection("checking");
        setConnectionMessage("");
      }

      try {
        const response = await fetch(`${cleanApiUrl}/ready`);

        if (!response.ok) {
          throw new Error("الخدمة غير جاهزة حاليًا.");
        }

        setConnection("connected");
        setConnectionMessage("الخدمة تعمل وجاهزة لاستقبال الأسئلة.");
      } catch {
        setConnection("error");
        setConnectionMessage(
          "تعذر الوصول إلى الخدمة أو أنها غير جاهزة. راجع حالة الخادم."
        );
      }
    },
    [cleanApiUrl]
  );

  useEffect(() => {
  void checkConnection();
}, [checkConnection]);

  async function submitQuestion(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmedQuestion = question.trim();
    if (!trimmedQuestion || isSending) return;

    const userMessage: Message = {
      id: crypto.randomUUID(),
      role: "user",
      content: trimmedQuestion,
    };
    setMessages((current) => [...current, userMessage]);
    setQuestion("");
    setIsSending(true);

    try {
      const response = await fetch(`${cleanApiUrl}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: trimmedQuestion }),
      });

      if (!response.ok) {
        let detail = "تعذر معالجة السؤال. حاول مرة أخرى.";
        try {
          const errorBody: unknown = await response.json();
          if (
            typeof errorBody === "object" &&
            errorBody !== null &&
            "detail" in errorBody &&
            typeof errorBody.detail === "string"
          ) {
            detail = errorBody.detail;
          }
        } catch {
          // Keep the readable fallback when the service does not return JSON.
        }
        throw new Error(detail);
      }

      const result = parseAnswerResult(await response.json());
      if (!result) {
        throw new Error("استجابة الخدمة غير متوقعة.");
      }

      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: result.answer,
          ...(typeof result.disclaimer === "string" && result.disclaimer
            ? { disclaimer: result.disclaimer }
            : {}),
        },
      ]);
    } catch (error) {
      const message =
        error instanceof TypeError
          ? "تعذر الاتصال بالخدمة. تأكد من تشغيلها ومن سماحها بالاتصال من المتصفح."
          : error instanceof Error
            ? error.message
            : "حدث خطأ أثناء الاتصال بالخدمة.";
      setMessages((current) => [
        ...current,
        { id: crypto.randomUUID(), role: "assistant", content: message },
      ]);
    } finally {
      setIsSending(false);
    }
  }

  function clearConversation() {
    setMessages([]);
    setQuestion("");
  }

  return (
    <div className="min-h-screen bg-background text-foreground" dir="rtl">
      <div className="mx-auto grid min-h-screen max-w-[1500px] grid-cols-1 lg:grid-cols-[318px_minmax(0,1fr)]">
        <aside className="border-b border-sidebar-border bg-sidebar text-sidebar-foreground lg:sticky lg:top-0 lg:h-screen lg:border-b-0 lg:border-l">
          <div className="flex h-full flex-col px-5 py-5 sm:px-7 lg:px-6 lg:py-7">
            <div className="flex items-center gap-3">
              <div className="flex size-11 shrink-0 items-center justify-center rounded-xl bg-primary text-primary-foreground">
                <Scale aria-hidden="true" className="size-6" />
              </div>
              <div>
                <p className="text-[15px] font-bold">المساعد القانوني</p>
                <p className="mt-0.5 text-xs text-muted-foreground">القانون المدني المصري</p>
              </div>
            </div>

            <div className="mt-8 hidden h-px bg-sidebar-border lg:block" />

            <details className="group mt-5 lg:hidden">
              <summary className="flex cursor-pointer list-none items-center justify-between py-2 text-sm font-semibold">
                <span className="flex items-center gap-2">
                  <ChevronDown aria-hidden="true" className="size-4 transition-transform group-open:rotate-180" />
                  إعدادات الاتصال ومعلومات الخدمة
                </span>
              </summary>
              <div className="pb-2 pt-4">
                <SidebarContent
                  apiUrl={apiUrl}
                  connection={connection}
                  connectionMessage={connectionMessage}
                  messagesCount={messages.length}
                  onApiUrlChange={setApiUrl}
                  onCheckConnection={checkConnection}
                  onClearConversation={clearConversation}
                />
              </div>
            </details>

            <div className="hidden lg:block">
              <SidebarContent
                apiUrl={apiUrl}
                connection={connection}
                connectionMessage={connectionMessage}
                messagesCount={messages.length}
                onApiUrlChange={setApiUrl}
                onCheckConnection={checkConnection}
                onClearConversation={clearConversation}
              />
            </div>

            <div className="mt-auto hidden pt-8 lg:block">
              <div className="flex items-center justify-between border-t border-sidebar-border pt-5 text-xs text-muted-foreground">
                <span>الإصدار 0.1.0</span>
                <span className="inline-flex items-center gap-1.5">
                  <ShieldCheck aria-hidden="true" className="size-3.5" />
                  مساحة خاصة
                </span>
              </div>
            </div>
          </div>
        </aside>

        <main className="flex min-h-[calc(100vh-74px)] flex-col lg:min-h-screen">
          <header className="flex min-h-[76px] items-center justify-between border-b border-border px-5 sm:px-8 lg:px-12">
            <div className="flex items-center gap-2 text-sm text-muted-foreground">
              <MessageSquareText aria-hidden="true" className="size-4 text-primary" />
              <span>مساحة الأسئلة</span>
            </div>
            <div className="flex items-center gap-2 rounded-full border border-border bg-card px-3 py-1.5 text-xs text-muted-foreground">
              <span className={`size-2 rounded-full ${connection === "connected" ? "bg-success" : "bg-muted-foreground/40"}`} />
              {connection === "connected" ? "الخدمة متصلة" : "بانتظار الاتصال"}
            </div>
          </header>

          <div className="mx-auto flex w-full max-w-[940px] flex-1 flex-col px-5 pb-5 pt-9 sm:px-8 sm:pt-12 lg:px-12">
            <div className="mb-8">
              <div className="mb-3 inline-flex items-center gap-2 text-sm font-semibold text-primary">
                <Sparkles aria-hidden="true" className="size-4" />
                <span>بحث قانوني ذكي</span>
              </div>
              <h1 className="text-2xl font-bold leading-tight sm:text-[30px]">
                المساعد القانوني المصري
              </h1>
              <p className="mt-3 max-w-2xl text-sm leading-7 text-muted-foreground sm:text-base">
                اسأل عن أحكام القانون المدني المصري، واستكشف إجابات مرتبطة بالنصوص القانونية ذات الصلة.
              </p>
            </div>

            <section className="flex flex-1 flex-col" aria-label="المحادثة القانونية">
              {messages.length === 0 ? (
                <div className="flex flex-1 flex-col justify-center pb-8">
                  <div className="mb-6 flex size-14 items-center justify-center rounded-2xl border border-border bg-card text-primary shadow-sm">
                    <Scale aria-hidden="true" className="size-7" />
                  </div>
                  <h2 className="text-xl font-bold">أهلًا بك، كيف أساعدك؟</h2>
                  <p className="mt-2 max-w-xl text-sm leading-7 text-muted-foreground">
                    اكتب سؤالك باللغة العربية، وسيبحث المساعد في النصوص القانونية لإعداد إجابة واضحة.
                  </p>

                  <div className="mt-8">
                    <p className="mb-3 text-xs font-semibold text-muted-foreground">ابدأ بأحد الأسئلة التالية</p>
                    <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap">
                      {SUGGESTIONS.map((suggestion) => (
                        <Button
                          key={suggestion}
                          type="button"
                          variant="outline"
                          className="h-auto justify-start whitespace-normal px-3 py-2.5 text-right text-xs leading-5"
                          onClick={() => setQuestion(suggestion)}
                        >
                          <CircleHelp aria-hidden="true" className="size-4 shrink-0 text-primary" />
                          {suggestion}
                        </Button>
                      ))}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="flex-1 space-y-7 pb-7" aria-live="polite">
                  {messages.map((message) => (
                    <article
                      key={message.id}
                      className={`flex flex-col ${message.role === "user" ? "items-start" : "items-end"}`}
                    >
                      <div className={`mb-2 flex items-center gap-2 text-xs font-semibold ${message.role === "user" ? "text-muted-foreground" : "text-primary"}`}>
                        {message.role === "user" ? (
                          <>
                            <span className="size-2 rounded-full bg-muted-foreground/50" />
                            أنت
                          </>
                        ) : (
                          <>
                            <Scale aria-hidden="true" className="size-4" />
                            المساعد القانوني
                          </>
                        )}
                      </div>
                      <div
                        className={`max-w-[92%] whitespace-pre-wrap rounded-xl px-4 py-3 text-sm leading-7 sm:max-w-[82%] ${
                          message.role === "user"
                            ? "rounded-tr-sm bg-primary text-primary-foreground"
                            : "rounded-tl-sm border border-border bg-card text-card-foreground"
                        }`}
                      >
                        {message.content}
                      </div>
                      {message.disclaimer ? (
                        <div className="mt-3 max-w-[92%] border-r-2 border-warning bg-warning-soft px-4 py-3 text-xs leading-6 text-foreground sm:max-w-[82%]">
                          {message.disclaimer}
                        </div>
                      ) : null}
                    </article>
                  ))}
                  {isSending ? (
                    <div className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
                      <LoaderCircle aria-hidden="true" className="size-4 animate-spin text-primary" />
                      جاري البحث في النصوص القانونية وإعداد الإجابة...
                    </div>
                  ) : null}
                </div>
              )}
            </section>

            <form onSubmit={submitQuestion} className="sticky bottom-0 border-t border-border bg-background/95 pb-2 pt-5 backdrop-blur-sm">
              <div className="rounded-xl border border-input bg-card p-3 shadow-sm focus-within:ring-2 focus-within:ring-ring/40">
                <label htmlFor="legal-question" className="sr-only">اكتب سؤالك القانوني</label>
                <Textarea
                  id="legal-question"
                  value={question}
                  onChange={(event) => setQuestion(event.target.value)}
                  placeholder="اكتب سؤالك القانوني هنا..."
                  maxLength={2000}
                  rows={2}
                  className="min-h-[64px] resize-y border-0 bg-transparent px-1 text-sm leading-6 shadow-none focus-visible:ring-0"
                  disabled={isSending}
                />
                <div className="mt-2 flex items-center justify-between border-t border-border pt-2">
                  <span className="text-[11px] text-muted-foreground">حتى ٢٠٠٠ حرف</span>
                  <Button type="submit" size="sm" disabled={!question.trim() || isSending}>
                    {isSending ? (
                      <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />
                    ) : (
                      <Send aria-hidden="true" className="size-4" />
                    )}
                    إرسال السؤال
                  </Button>
                </div>
              </div>
              <p className="mt-3 text-center text-[11px] leading-5 text-muted-foreground">
                الإجابات للمعلومات العامة ولا تُغني عن استشارة محامٍ مختص.
              </p>
            </form>
          </div>
        </main>
      </div>
    </div>
  );
}

function parseAnswerResult(value: unknown): { answer: string; disclaimer?: string } | null {
  if (typeof value !== "object" || value === null) return null;
  const answer = Reflect.get(value, "answer");
  const disclaimer = Reflect.get(value, "disclaimer");
  if (typeof answer !== "string") return null;
  return {
    answer,
    ...(typeof disclaimer === "string" && disclaimer ? { disclaimer } : {}),
  };
}

type SidebarContentProps = {
  apiUrl: string;
  connection: ConnectionState;
  connectionMessage: string;
  messagesCount: number;
  onApiUrlChange: (value: string) => void;
  onCheckConnection: () => void;
  onClearConversation: () => void;
};

function SidebarContent({
  apiUrl,
  connection,
  connectionMessage,
  messagesCount,
  onApiUrlChange,
  onCheckConnection,
  onClearConversation,
}: SidebarContentProps) {
  return (
    <div className="space-y-7 pt-1">
      <section>
        <div className="mb-3 flex items-center gap-2">
          <Wifi aria-hidden="true" className="size-4 text-primary" />
          <h2 className="text-sm font-bold">إعدادات الاتصال</h2>
        </div>
        <label htmlFor="api-url" className="mb-2 block text-xs text-muted-foreground">
          عنوان خدمة API
        </label>
        <Input
          id="api-url"
          type="url"
          dir="ltr"
          value={apiUrl}
          onChange={(event) => onApiUrlChange(event.target.value)}
          placeholder="http://127.0.0.1:8000"
          className="h-10 text-left text-xs"
        />
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="mt-2 w-full"
          onClick={onCheckConnection}
          disabled={connection === "checking"}
        >
          {connection === "checking" ? (
            <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />
          ) : connection === "connected" ? (
            <Check aria-hidden="true" className="size-4" />
          ) : connection === "error" ? (
            <WifiOff aria-hidden="true" className="size-4" />
          ) : (
            <Wifi aria-hidden="true" className="size-4" />
          )}
          فحص الاتصال
        </Button>
        {connectionMessage ? (
          <p
            className={`mt-2 flex items-start gap-1.5 text-xs leading-5 ${connection === "connected" ? "text-success" : "text-destructive"}`}
            role="status"
          >
            {connection === "connected" ? (
              <Check aria-hidden="true" className="mt-0.5 size-3.5 shrink-0" />
            ) : (
              <AlertCircle aria-hidden="true" className="mt-0.5 size-3.5 shrink-0" />
            )}
            {connectionMessage}
          </p>
        ) : null}
      </section>

      <div className="h-px bg-sidebar-border" />

      <section>
        <h2 className="mb-3 text-sm font-bold">عن المساعد</h2>
        <p className="text-xs leading-6 text-muted-foreground">
          أداة سؤال وجواب تساعدك على استكشاف نصوص القانون المدني المصري والإجابات المرتبطة بها.
        </p>
        <div className="mt-4 flex flex-wrap gap-2">
          <span className="rounded-md border border-sidebar-border px-2 py-1 text-[11px] text-muted-foreground">القانون المدني</span>
          <span className="rounded-md border border-sidebar-border px-2 py-1 text-[11px] text-muted-foreground">Hybrid Retrieval</span>
          <span className="rounded-md border border-sidebar-border px-2 py-1 text-[11px] text-muted-foreground">FastAPI</span>
          <span className="rounded-md border border-sidebar-border px-2 py-1 text-[11px] text-muted-foreground">Groq LLM</span>
          <span className="rounded-md border border-sidebar-border px-2 py-1 text-[11px] text-muted-foreground">Retrieval-Augmented Generation (RAG)</span>

        </div>
      </section>

      <div className="h-px bg-sidebar-border" />

      <section>
        <div className="mb-3 flex items-center gap-2">
          <Clock3 aria-hidden="true" className="size-4 text-primary" />
          <h2 className="text-sm font-bold">المحادثة الحالية</h2>
        </div>
        <p className="mb-3 text-xs text-muted-foreground">
          {messagesCount > 0 ? `${messagesCount} رسالة في هذه الجلسة` : "لم تبدأ المحادثة بعد"}
        </p>
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="w-full"
          onClick={onClearConversation}
          disabled={messagesCount === 0}
        >
          <Trash2 aria-hidden="true" className="size-4" />
          مسح المحادثة
        </Button>
      </section>

      <div className="border-t border-sidebar-border pt-4 text-center text-[11px] text-muted-foreground lg:hidden">
        الإصدار 0.1.0 · مساحة خاصة
      </div>
    </div>
  );
}