# AgentFlow (`.awf`)

زبان دامنه‌محور برای تعریف و **اجرای** گردش‌کارهای چندعاملی.

پروژه درس طراحی زبان‌های برنامه‌نویسی — نیمسال اول ۱۴۰۵.

**مخزن عمومی:** https://github.com/alavi-seyed/agentflow

این پیاده‌سازی یک زنجیره کامل و واقعی است:

```
فایل .awf  ->  Lexer  ->  Parser  ->  AST  ->  تحلیل معنایی و DAG  ->  مفسر  ->  خروجی
```

هیچ‌جای پروژه از `eval()` یا `exec()` استفاده نشده، هیچ کتابخانه پارسر یا لکسر بیرونی هم دخیل نیست. پارسر و مفسر دست‌نویس‌اند.

## شروع سریع

```powershell
python -m agentflow --run examples/run_basic.awf          # اجرای یک برنامه
python -m agentflow --run --trace examples/run_retry.awf  # اجرا با ردپای گام‌به‌گام
python -m agentflow --check examples/valid_full.awf       # فقط بررسی، بدون اجرا
python -m agentflow --ast examples/parse_ok.awf           # نمایش درخت نحوی
python -m agentflow --tokens examples/hello.awf           # نمایش جریان توکن
python -m agentflow --graph examples/valid_full.awf       # گراف وابستگی به شکل Mermaid
python -m agentflow --dot examples/valid_full.awf         # همان گراف به شکل Graphviz
python -m pytest                                          # اجرای تست‌ها
```

## شش حالت کاری و چهار کد خروج

| حالت | کار | کد خروج |
|---|---|---|
| `--tokens` | فقط تحلیل واژگانی | ۱ = خطای واژگانی |
| `--ast` | واژگانی + نحوی | ۲ = خطای نحوی |
| `--check` | تا تحلیل معنایی و DAG | ۳ = خطای معنایی/دامنه |
| `--graph` | گراف وابستگی به شکل Mermaid | همان |
| `--dot` | گراف وابستگی به شکل Graphviz DOT | همان |
| `--run` | اجرای کامل | ۴ = خطای زمان اجرا |

خطاها همیشه با کد، بازه دقیق و نشانگر `^^^` زیر همان کلمه چاپ می‌شوند.

## گراف وابستگی

خروجی `--graph` را می‌توان مستقیم در Markdown یا `mermaid.live` انداخت. نمودار زیر همان خروجی واقعی `examples/valid_full.awf` است و GitHub خودش آن را رندر می‌کند:

```mermaid
flowchart TD
    ag1(["Researcher - Academic Literature Search"])
    ag2(["Analyst - Data Verification and Scoring"])
    ag3(["Writer - Technical Report Drafting"])
    ag4(["Reviewer - Quality Assurance"])
    tk1["CollectSources [RETRY, SIMULATE]"]
    tk2["VerifyMetrics [RETRY, SIMULATE]"]
    tk3["DraftReport [SIMULATE]"]
    tk4["FinalReview"]
    ag1 -. runs .-> tk1
    ag2 -. runs .-> tk2
    ag3 -. runs .-> tk3
    ag4 -. runs .-> tk4
    tk1 --> tk2
    tk2 --> tk3
    tk3 --> tk4
    tk2 --> tk4
    classDef agent fill:#efedf7,stroke:#241a4d,stroke-width:1px
    classDef task fill:#ffffff,stroke:#3b2a7a,stroke-width:1px
    class ag1,ag2,ag3,ag4 agent
    class tk1,tk2,tk3,tk4 task
```

گره بیضی یک عامل است، گره مستطیل یک وظیفه، فلش نقطه‌چین «چه کسی وظیفه را اجرا می‌کند» و فلش توپر ترتیب وابستگی را نشان می‌دهد. اگر برنامه دور داشته باشد، `--graph` مثل بقیه حالت‌ها با کد ۳ و خطای `E-DOM-03` رد می‌شود و نمودار چاپ نمی‌کند.

## یک برنامه نمونه

```
AGENT Researcher ROLE "Web Search";

TASK Search WITH Researcher RETRY 2 SIMULATE FAIL_TIMES 2;
TASK Draft WITH Writer DEPENDS ON Search;

AFTER Search FAILURE {
    PRINT("search failed, retrying later");
}

LET maxRetries : NUMBER = 2;

RUN Search;
EXECUTE WORKFLOW;
```

## ساختار پروژه

| مسیر | نقش |
|---|---|
| `agentflow/tokens.py` | انواع توکن و جدول کلمات کلیدی |
| `agentflow/lexer.py` | اسکنر کاراکتربه‌کاراکتر دست‌نویس |
| `agentflow/diagnostics.py` | ساختار خطا و چاپگر با `^^^` |
| `agentflow/ast.py` | گره‌های تغییرناپذیر درخت نحوی با بازه مبدأ |
| `agentflow/parser.py` | پارسر نزولی بازگشتی، یک تابع برای هر قاعده گرامر |
| `agentflow/semantics.py` | جدول نماد، بررسی نوع و دامنه، اعتبارسنجی DAG |
| `agentflow/runtime.py` | مفسر پیمایش‌درخت و موتور گردش‌کار (`RETRY`، `AFTER`) |
| `agentflow/cli.py` | خط فرمان |
| `docs/spec/` | اسناد منجمد فاز ۱ و ۱.۱ (گرامر، معناشناسی، خطاها) |
| `docs/spec/02-GRAMMAR-EBNF.txt` | گرامر EBNF، شامل گرامر پایه بخش ۴ صورت پروژه |
| `tests/fixtures/invalid/` | ۱۸ برنامه نامعتبر با جدول کد انتظاری |

## انطباق با صورت پروژه

| شرط صورت پروژه | وضعیت |
|---|---|
| گرامر پایه بخش ۴ بدون تغییر | ✅ حفظ شده، دستورهای دامنه فقط از راه `domain_statement` |
| Lexer، Parser و Interpreter واقعی | ✅ هر سه دست‌نویس و مستقل |
| بدون `eval()` / `exec()` | ✅ در کل مخزن هیچ فراخوانی‌ای نیست |
| اجرای برنامه‌های جدید بدون تغییر کد | ✅ `--run <file>` هر فایل `.awf` را اجرا می‌کند |
| حداقل ۴ دستور دامنه | ✅ ۷ دستور (`AGENT`، `TASK`، `DEPENDS`، `AFTER`، `RUN`، `EXECUTE WORKFLOW`، بندهای `RETRY`/`SIMULATE`) |
| حداقل ۲ مفهوم دامنه | ✅ `Agent`، `Task`، `Workflow` |
| حداقل ۲ خطای دامنه | ✅ ۷ کد `E-DOM-01..07` |
| ۲ برنامه معتبر + چهار نوع خطا | ✅ ۶ برنامه معتبر، ۱۸ نمونه نامعتبر |
| افشای استفاده از ابزار هوش مصنوعی | ✅ `docs/AI_USAGE.md` |

## تست‌ها

```powershell
python -m pytest -q        # ۱۱۸ تست
python -m mypy --strict agentflow
python tools/verify_fixtures.py   # ۱۸/۱۸ فیکسچر با کد درست
```

## چیزهایی که فراتر از حداقل پروژه ساخته شده

| مورد | مسیر | چه چیزی اضافه می‌کند |
|---|---|---|
| گزارش نهایی ۱۱ صفحه‌ای | `report/AgentFlow-Report.pdf` | مستند کامل فارسی با گرامر، جدول ۲۵ کد خطا و شواهد اجرا |
| افزونه ویرایشگر | `vscode-awf/` | رنگ‌آمیزی نحو، تطبیق براکت و ۱۲ قطعه کد آماده برای `.awf` |
| گراف وابستگی | `--graph` / `--dot` | نمودار Mermaid و Graphviz از همان DAG اعتبارسنجی‌شده |
| یکپارچه‌سازی پیوسته | `.github/workflows/ci.yml` | اجرای تست و mypy روی سه نسخه پایتون در هر تغییر |
| دموی تک‌دستوری | `demo.ps1` | کل خط لوله و هر چهار کلاس خطا در یک اجرا |
| بسته تحویل | `dist/AgentFlow-submission.zip` | آرشیو تمیز و بدون کش برای ارسال |

## پوشش تست‌ها

پوشش: هر نوع توکن، هر پنج کد خطای واژگانی، هر چهار کد خطای نحوی، قواعد معنایی، دور در DAG، هر هفت کد خطای دامنه، و اجرای واقعی با `RETRY` و `AFTER`.
