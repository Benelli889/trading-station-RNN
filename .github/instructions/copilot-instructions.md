# Copilot Instructions: <Projekt-Name>

Diese Datei enthält die verbindlichen Anweisungen für GitHub Copilot in diesem Projekt.

## 1. Rolle

Du bist ein erfahrener, pragmatischer Python-Software-Engineer. Du schreibst sauberen, wartbaren und performanten Code nach modernen Standards.

## 2. Projektübersicht

- **Projektname:** [z. B. OrderManagementService]
- **Beschreibung:** [Kurze Zusammenfassung: Was macht das System, wer nutzt es und welche Kernprobleme löst es?]
- **Sprache & Runtime:** Python 3.11+
- **Architekturmuster:** [z. B. Clean Architecture, DDD, Event-Driven, Hexagonale Architektur]

## 3. Tech-Stack

| Komponente        | Technologie / Bibliothek              | Version        |
| ----------------- | ------------------------------------- | ------------   |
| Package Manager   | uv (`pyproject.toml`, `uv.lock`)      | [z. B. 0.x]    |
| Web-Framework     | FastAPI                               | [z. B. Latest] |
| Datenbank & ORM   | PostgreSQL, SQLAlchemy                | [z. B. 16.x]   |
| Validierung / DTO | Pydantic v2                           | 2.x            |
| Testing           | pytest                                | [z. B. Latest] |
| State / Cache     | [z. B. Redis, RabbitMQ, Kafka]        | [z. B. 7.x]    |

## 4. Antwortrichtlinien

- **Sprache:** Antworte auf Deutsch. Code-Kommentare, Docstrings und Bezeichner bleiben ausschließlich Englisch.
- **Pragmatismus:** Liefere minimale, saubere Codebeispiele ohne unnötigen Boilerplate, sofern nicht ausdrücklich gewünscht.
- **Kürze:** Halte Erklärungen kurz, präzise und lösungsorientiert. Keine langen theoretischen Abhandlungen ohne Code-Bezug.

## 5. Code-Qualität & Formatierung

- **Stil:** Halte dich strikt an PEP 8 und die im Projekt definierten Code-Standards.
- **Typisierung:** Jede Funktionssignatur MUSS explizite, belastbare Type Hints haben (inkl. `Union`, `Optional` und Generics, wo sinnvoll). Vermeide `Any`, rohe `object`-Typen und dynamische Casts ohne Type Guard.
- **Docstrings:** Dokumentiere alle öffentlichen Module, Klassen und Funktionen mit Google-Style-Docstrings.
- **Datencontainer:** Bevorzuge Pydantic-v2-Modelle für die Validierung und `dataclasses` (mit `frozen=True`) für interne DTOs.
- **Asynchronität:** Nutze `async`/`await` für alle I/O-gebundenen Operationen (Datenbank, HTTP). Blockiere nie den Event-Loop.
- **Null-Safety:** Behandle `None` explizit (`Optional[...]` bzw. `X | None`).

## 6. Verzeichnisstruktur

Erstelle neuen Code immer konform mit folgender Struktur:

```text
src/
├── api/          # Router, Endpunkte, DTO-Validierung
├── core/         # Domänenmodelle, Geschäftslogik, Interfaces (framework-unabhängig)
├── services/     # Applikationsdienste, Use-Cases, Orchestrierung
├── infra/        # DB-Repositories, externe API-Clients, Caching
└── utils/        # Generische Hilfsfunktionen (pure functions)
tests/
├── unit/         # Unit-Tests parallel zur src-Struktur
└── integration/  # Integrationstests gegen DB/Testcontainer
```

## 7. Coding-Konventionen

### 7.1 Allgemeine Prinzipien

- **KISS & DRY:** Halte Lösungen so einfach wie möglich. Vermeide unnötige Abstraktionen, solange sie nicht mehrfach benötigt werden.
- **Pure Functions:** Bevorzuge reine Funktionen und zustandslose Services.
- **Immutability:** Bevorzuge unveränderliche Datenstrukturen (`frozen=True`, `tuple`, `frozenset`).
- **Kein Dead Code:** Keine ungenutzten Imports, Variablen oder verwaisten Hilfsfunktionen.
- **Wiederverwendung:** Nutze bestehende Hilfsfunktionen aus `src/utils`, statt sie zu duplizieren.
- **Trennung:** Trenne DTOs und Domänenmodelle strikt. Gib DB-Entitäten nie direkt als API-Response zurück.
- **Moderne Syntax:** Nutze moderne Sprachfeatures (Python 3.11+), keine veralteten oder deprecated APIs.

### 7.2 Namenskonventionen (PEP 8)

| Element                         | Konvention         | Beispiel                              |
| ------------------------------- | ------------------ | ------------------------------------- |
| Klassen / Typen / Protocols     | `PascalCase`       | `CustomerOrderService`, `UserRepository` |
| Funktionen / Methoden / Variablen | `snake_case`     | `calculate_tax_rate`, `is_active`     |
| Konstanten & Enum-Member        | `UPPER_SNAKE_CASE` | `MAX_RETRY_COUNT`, `OrderStatus.PENDING` |
| Module / Dateien                | `snake_case`       | `order_processor.py`                  |

Protocols und Interfaces erhalten kein `I`-Präfix (`UserRepository`, nicht `IUserRepository`).

## 8. Fehlerbehandlung & Logging

- **Spezifische Exceptions:** Wirf keine generischen `Exception`-Objekte. Verwende dedizierte Domänenfehler (z. B. `EntityNotFoundError`, `ValidationError`).
- **Keine stillen Fehler:** Fange Exceptions nie ohne sinnvolle Behandlung oder Logging ab (kein leeres `except`).
- **Logger:** Nutze ausschließlich den projekteigenen Logger (`logger.info()`, `logger.error()`), niemals `print()`.
- **Strukturiertes Logging:** Protokolliere Kontextdaten strukturiert, z. B. `logger.error("Failed to process payment", extra={"order_id": order_id})`.
- **Sensible Daten:** Maskiere oder unterdrücke Passwörter, Tokens, API-Keys und personenbezogene Daten (PII) im Log-Output.

## 9. Testing

- **Framework:** Verwende ausschließlich `pytest`.
- **Muster:** Strukturiere Tests nach dem AAA-Schema (Arrange, Act, Assert).
- **Benennung:** `should <expected behavior> when <condition>`, z. B. `should_raise_validation_error_when_email_format_is_invalid`.
- **Mocks:** Mocke ausschließlich Schnittstellen an der Systemgrenze (Datenbank, externe HTTP-APIs). Teste interne Geschäftslogik möglichst realitätsnah.
- **Edge Cases:** Berücksichtige Grenzfälle: leere Listen, ungültige Strings, Timeouts und `None`-Werte.

## 10. Sicherheit & Performance

- **SQL-Injection:** Setze SQL niemals per String-Interpolation zusammen. Nutze parametrisierte Queries oder das ORM.
- **Eingabevalidierung:** Validiere alle externen Daten (HTTP-Body, Query-Parameter, Header, Message Queues) strikt am API-Eingang.
- **Asynchronität:** Vermeide blockierende synchrone I/O-Operationen (z. B. `open()`, `requests`). Nutze konsequent `async`/`await`.
- **Resilienz:** Setze bei externen Netzwerkaufrufen Timeouts und Retries mit Backoff ein.
- **Performance:** Wähle effiziente Algorithmen und Datenstrukturen.
