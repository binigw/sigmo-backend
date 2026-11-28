# Sigmo V2 — የ Production Deployment መመሪያ (አማርኛ)

ይህ መረጃ የመጀመሪያ ደንበኛ (first customer) አገልግሎት ለመጀመር የሚያስፈልጉትን
ሁሉንም ደረጃዎች ይዟል። አሁን ያለው ቀጥታ አገልግሎት፦
**https://sigmo-backend-w4cx.onrender.com** (Render, Frankfurt)።

---

## 1. ማጣቀሻ (Architecture)

```
Physical ESP32 ──(per-device X-API-Key)──► Render FastAPI
Signed-in user ──(Supabase Bearer + DB role)──► Render protected user routes
Admin browser ──► Vercel server proxy ──(server Admin key + caller Bearer)──► Render Admin routes
                                                        │
                                                        ▼
                                                Supabase PostgreSQL
```

---

## 2. Credentials እና human authorization

| Credential/principal | የተፈቀደለት ስራ | የማይፈቀድለት |
|---|---|---|
| Per-device credential | የተመዘገበው physical ESP32 ወደ telemetry endpoint መላክ | Human reads፣ Admin action፣ ሌላ motor/device identity |
| Valid Technician Bearer + DB role | የተፈቀዱ operational reads/actions | Executive data እና Admin mutations |
| Valid Admin Bearer + DB role | Admin user operations | Server-held keyን browser ውስጥ መቀበል |
| Server-held Admin key + valid caller Bearer | Render Admin trust boundary | Static key-only access |

`dashboard` scope ያለው legacy compatibility value human authorization አይሰጥም። Protected human routes valid Supabase Bearer እና `public.user_roles` DB role ይጠይቃሉ።

Production API credentials Render secret store ውስጥ ብቻ ይኖራሉ። `SIGMO_API_KEYS` የ device/dashboard እና legacy Admin bundle ነው፤ `admin` እና `dashboard` entry `key:scope` format ይጠቀማሉ፣ physical node ግን `key:device:DEVICE_ID:MOTOR_ID` ብሎ ከአንድ device እና ከአንድ motor ጋር server-side መታሰር አለበት። `key:device` ብቻ የሆነ legacy/unbound entry startupን አያቆምም፣ ግን telemetry ሁሉ በ`device_binding_required` 403 fail-closed ይደረጋል።

Render ላይ ያለው dedicated server-only `SIGMO_ADMIN_API_KEY` additive ነው፤ የተደበቀውን `SIGMO_API_KEYS` bundle ሳይነካ Admin credential ለማዞር ያስችላል። Render `SIGMO_ADMIN_API_KEY` እና Vercel Production `SIGMO_ADMIN_API_KEY` **ተመሳሳይ raw credential** መያዝ አለባቸው፤ `:admin` suffix፣ comma፣ quotes ወይም variable name በvalue ውስጥ አይገባም። Documentation፣ source፣ build log፣ screenshot ወይም chat ውስጥ real credential ፈጽሞ አይገባም።

> **የ Render value ጥንቃቄ:** `SIGMO_API_KEYS=` ወይም `SIGMO_ADMIN_API_KEY=` የሚለውን በvalue ውስጥ አይጨምሩ፣ valueን በquote አይክበቡ፣ semicolon አይጠቀሙ። Malformed entry application startupን fail-closed ያደርጋል፤ diagnostics raw credentialን አያትሙም። Rotation ላይ መጀመሪያ Render dedicated variableን ያስቀምጡ እና direct acceptance ያረጋግጡ፤ ከዚያ Vercel Production variableን ያዘምኑ። Existing `SIGMO_API_KEYS` entries successful overlap verification እስኪጠናቀቅ አይወገዱ።

**ESP32:** Active firmware `X-API-Key` headerን ከuntracked `sigmo_secrets.h` የተጫነውን real `DEVICE_API_KEY` variable በመጠቀም ይልካል። Source ውስጥ literal value ማስገባት የተከለከለ ነው።

**Frontend:** Current Supabase session access tokenን `Authorization: Bearer` header ላይ ይልካል። `VITE_API_KEY` ወይም browser-held Admin key መጠቀም የተከለከለ ነው።

---

## 3. Supabase PostgreSQL ማዘጋጀት (የመጨረሻው የግድ እርምጃ!)

ያለ Supabase አገልግሎቱ ingest + verdict ብቻ ይሰጣል — telemetry አይቀመጥም፣
RUL አይሰላም፣ asset registry አይሰራም (degraded mode)።

1. **[supabase.com](https://supabase.com)** በመግባት ነባሩን SIGMO project ይምረጡ። **አዲስ project አይፍጠሩ**፤ ይህ deployment ነባሩን database እና ታሪኩን መጠበቅ አለበት።
2. ነባሩ project paused/deleted/unavailable ከሆነ በዚያው account/organization ውስጥ restore ወይም resume ያድርጉ። የተሳሳተ project በመገመት አይቀይሩ።
3. **Connect** (ወይም Project Settings → Database) → **Connection pooling → Session mode** ይምረጡ። Supabase የሚያቀርበውን actual existing-project URI በprivate credential manager ውስጥ ያስቀምጡ፤ documentation፣ chat ወይም source ውስጥ አይቅዱት።
4. **Session mode (port 5432)** ይመረጣል። በ Render ላይ ያለው ነባር URI Transaction mode (port 6543) ከሆነም backend `statement_cache_size=0` በመጠቀም ይደግፈዋል። TLS backend ውስጥ ሁልጊዜ `require` ነው፤ URI `verify-ca`/`verify-full` ካለው ጠንካራ setting ይጠበቃል።
5. Actual URIን Render → `sigmo-backend` → Environment ውስጥ `DATABASE_URL` secret አድርገው ያስቀምጡ እና Save ያድርጉ። Secret valueን deployment log፣ screenshot ወይም chat ውስጥ አያሳዩ።
6. Render Shell ውስጥ credential-safe read-only diagnosis ለማድረግ `python scripts/diagnose_database.py --expected-project-ref dqifynbqehvzhcmqytto` ያሂዱ። ይህ ref ከproduction frontend የተረጋገጠው public project identifier ነው። Output URI/host/user/password አያትምም፤ project-ref match፣ DNS፣ connection እና schema-ready boolean/code ብቻ ያሳያል።
7. **ማረጋገጫ፡** `https://sigmo-backend-w4cx.onrender.com/api/v2/health` ሲጎትቱ `"database_connected": true`, `"database_status": "connected"`, `"database_error_code": null` መሆኑን ያዩ። HTTP 200 ብቻ በቂ አይደለም።
8. **Schema በራስ-ሰር ይተገበራል** — ምንም SQL በእጅ መሮጥ አያስፈልግም፤ `schema.sql` በ startup እና ከtransient outage recovery በኋላ idempotent በሆነ መንገድ ይተገበራል (motors, telemetry_features, plant_config, fault_logs, baselines + 90-day cleanup)።

---

## 4. Commissioning Checklist (የመጀመሪያ ደንበኛ)

በዚህ ቅደም ተከተል፡

1. ✅ Supabase ተያይዟል (ከላይ ያለው ክፍል 3)
2. ✅ Asset registry ሙላ — `PUT /api/v2/admin/motor-assets/{motor_id}`
   (MCC Panel, Cabinet, Line/Zone, kW, RPM, Drive Type, የቤሪንግ ክፍል ቁጥር,
   downtime ወጪ/ሰዓት) — admin key ያስፈልጋል
   ⚠️ **ይሄ ከ ESP32 ቴሌሜትሪ በፊት መጀመር አለበት** — ያልተመዘገበ ሞተር ቴሌሜትሪ
   አሁን በ API ይታገዳል (422 + ግልጽ መልእክት፤ §11 Cold Start)። ምክንያቱም
   `telemetry_features.motor_id` የሚመለከተው `motors` ሠንጠረዥ ነው (FK)።
3. ✅ የንግድ ወጪዎች ሙላ — `PUT /api/v2/admin/plant-config/energy_tariff_etb_per_kwh`
   (የ EEU ታሪፍ) + `default_downtime_cost_etb_per_hour` + ከተለካ
   `plant_power_factor` + `operating_hours_per_month`
4. ✅ ESP32 ኖዶችን በ device key ያዋቅሩ (16 × 2048-ናሙና frames @ 10240 Hz)
5. ✅ Replit dashboard ላይ dashboard key ያስገቡ
6. ✅ የመጀመሪያ 24 ሰዓት telemetry ሲሰበሰብ RUL በራሱ ይጀምራል (§14.3 cold-start)፤
   በመጀመሪያ `"Calculating... (Insufficient Data)"` ማየት መደበኛ ነው

---

## 5. የተለመዱ ችግሮች (Troubleshooting)

| ምልክት | ምክንያት / መፍትሔ |
|---|---|
| Deploy failed + `Application startup failed` | failed deploy ውስጥ **የመጀመሪያውን traceback/error** ይክፈቱ። `Invalid SIGMO_API_KEYS entry #…` ከሆነ Admin/Dashboard `key:scope` ወይም device `key:device:DEVICE_ID:MOTOR_ID` exact format ያስተካክሉ። Public health 200 መመለሱ የቀድሞው release ጤናማ መሆኑን ብቻ ሊያሳይ ይችላል፤ failed release እንደተሳካ ማስረጃ አይደለም። |
| API-key-protected ጥሪ 503 | `SIGMO_API_KEYS` እና dedicated `SIGMO_ADMIN_API_KEY` ለሚፈለገው scope አልተዋቀሩም — Render Environment ያስተካክሉ |
| 401 | ቁልፍ የለም ወይም የተሳሳተ — `X-API-Key` header ያረጋግጡ |
| 403 | ትክክለኛ ቁልፍ ግን የተሳሳተ scope — ለምሳሌ dashboard key በ telemetry POST ላይ |
| telemetry POST 422 "not registered" | ሞተሩ በ Asset registry አልተመዘገበም — መጀመሪያ `PUT /api/v2/admin/motor-assets/{motor_id}` ቁምሉ፣ ከዚያ ESP32 እንደገና ይላክ (በኋላ በራሱ ይቀጥላል) |
| `database_connected: false` | `database_error_code` ይመልከቱ። `database_dns_failed` = host/project DNS አይፈታም፣ `database_auth_failed` = existing URI/password አይቀበልም፣ `database_connect_timeout`/`database_network_failed` = network/pooler unavailable፣ `database_schema_migration_failed` = idempotent DDL failed፣ `database_schema_unready` = required tables/columns የሉም። Render Shell ላይ sanitized diagnosis ያሂዱ፤ secret URIን አያትሙ። |
| የመጀመሪያ ጥሪ ቀላስ | Render free tier ከ15 ደቂቃ ስራ በሌለ በኋላ ያንቀላፋል (≈60ሰ ማስነሻ) — ለ24/7 Starter $7/ወር |

---

## 6. የምስራች ፋይሎች

| Repo | ይዘት |
|---|---|
| `github.com/binigw/sigmo-backend` | የሙሉ codebase (Render ከዚህ ይገነባል) |
| `huggingface.co/Bini-K/Sigmo-backend` | Model artifacts (tag-pinned `v6.20260925.045900`) |
| ይህ workspace (`sigmo_v2/`) | Source of truth — tests, corpora, trainer |

## AI Technician Analysis (optional env vars)

`POST /api/v2/ai/explain` feeds the real V2 telemetry evidence (health
index, THD, unbalance, crest factor, rotor sidebands, per-phase RMS,
the v6c verdict + probabilities, stage, RUL and the system's own
Amharic repair protocol) to a real LLM, which answers as an expert
motor technician in Amharic AND English. The route returns an honest
503 until one provider key is configured:

| Variable | Meaning |
|---|---|
| `OPENAI_API_KEY` | Use OpenAI (default model `gpt-4o-mini`) |
| `DEEPSEEK_API_KEY` | Use DeepSeek (default model `deepseek-chat`) |
| `GEMINI_API_KEY` | Use Google Gemini (default model `gemini-3.8-flash`) |
| `AI_PROVIDER` | Optional: force `openai`, `deepseek` or `gemini` |
| `OPENAI_MODEL` / `DEEPSEEK_MODEL` / `GEMINI_MODEL` | Optional model override |

Priority: explicit `AI_PROVIDER`, then the first key found
(openai -> deepseek -> gemini). No key = honest 503, never a fabricated
answer. Scope: dashboard/admin keys only.
