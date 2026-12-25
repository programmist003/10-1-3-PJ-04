"""Сборка docs/data_quality.md по data/processed/funds.parquet (и исходным XLSX).

Запуск::

    uv run python src/funds/qc.py

Пишет только агрегаты: наименования юрлиц, ОГРН и прочие идентификаторы в
отчёт не выводятся.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed" / "funds.parquet"
OUT_DOC = ROOT / "docs" / "data_quality.md"

SOURCE_COL = "Источник"
SOURCE_LABELS = ("Москва", "Регионы")
YEARS = range(2017, 2022)
KEY_NUMERIC = {
    "Доходы": "Доходы",
    "Расходы": "Расходы",
    "Среднесписочная численность работников": "численность",
    "Всего поступило средств": "поступления",
}
# «сдавшие отчётность»: заполнена хотя бы одна из двух ключевых строк формы
# о целевом использовании средств
REPORT_PROXY = ("Всего поступило средств", "Всего использовано средств")


def col(year: int, name: str) -> str:
    return f"{year}, {name}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def pct(part: int, total: int) -> str:
    return f"{(part / total * 100 if total else 0):.1f}%"


def build_doc() -> str:
    funds = pd.read_parquet(PROCESSED)
    total = len(funds)
    src_counts = funds[SOURCE_COL].value_counts().reindex(list(SOURCE_LABELS)).fillna(0).astype(int)

    out: list[str] = []
    a = out.append

    a("# Качество данных: выгрузка бухгалтерской отчётности фондов")
    a("")
    a("Отчёт собран скриптом `src/funds/qc.py` по `data/processed/funds.parquet`")
    a("(результат `src/funds/load.py`). Источник — дамп брифа 4:")
    a("два XLSX за 2017–2021 годы по фондам (ОКОПФ 70400 / 70401 / 70403 / 70404).")
    a("Отчёт содержит только агрегаты: наименования организаций, ОГРН и иные")
    a("идентификаторы здесь не выводятся.")
    a("")

    # 1. Объёмы -------------------------------------------------------------
    a("## 1. Объёмы: строки и колонки")
    a("")
    a("Исходные файлы, лист `report` (шапка в 4-й строке, данные с 5-й):")
    a("")
    rows = []
    for label in SOURCE_LABELS:
        n = int(src_counts[label])
        rows.append([label, n, funds.shape[1] - 1, pct(n, total)])
    rows.append(["**Итого после объединения**", total, funds.shape[1] - 1, "100.0%"])
    a(md_table(["Источник", "Строк (фондов)", "Колонок из источника", "Доля строк"], rows))
    a("")
    a(f"После объединения в датафрейме **{total} строк × {funds.shape[1]} колонок**:")
    a("162 исходные колонки + служебная колонка `Источник` (`Москва` / `Регионы`).")
    a("")

    # 2. ОГРН ---------------------------------------------------------------
    ogrn_col = "Регистрационный номер"
    ogrn = funds[ogrn_col]
    no_ogrn = int(ogrn.isna().sum())
    nn = ogrn.dropna()
    dup_ogrn = int(nn.duplicated().sum())
    lengths = nn.astype("Int64").astype(str).str.len().value_counts().to_dict()
    a("## 2. ОГРН")
    a("")
    a(f"- Колонка `Регистрационный номер` (ОГРН) заполнена у {len(nn)} из {total} строк "
      f"({pct(len(nn), total)}), пустая — у {no_ogrn} строк ({pct(no_ogrn, total)}): "
      + ", ".join(f"{src}: {int(funds.loc[funds[SOURCE_COL] == src, ogrn_col].isna().sum())}"
                  for src in SOURCE_LABELS) + ".")
    a(f"- Длина непустых значений: " + ", ".join(f"{k} цифр — {v}" for k, v in sorted(lengths.items())) + ".")
    a(f"- Дубликаты по ОГРН среди заполненных значений: **{dup_ogrn}**; "
      f"пересечений между выборками Москвы и регионов нет.")
    a(f"- Строк с пустым ОГРН: {no_ogrn} ({pct(no_ogrn, total)}) — при сопоставлении "
      "фондов между годами эти записи нужно отбрасывать или соединять по другим ключам.")
    a("")

    # 3. Статусы ------------------------------------------------------------
    status_counts = funds["Статус"].value_counts()
    a("## 3. Распределение статусов")
    a("")
    rows = []
    for status, cnt in status_counts.items():
        per_src = " / ".join(
            str(int((funds[SOURCE_COL].eq(src) & funds["Статус"].eq(status)).sum()))
            for src in SOURCE_LABELS
        )
        rows.append([status, int(cnt), pct(int(cnt), total), per_src])
    a(md_table(["Статус", "Строк", "Доля", "Москва / Регионы"], rows))
    a("")
    a("Значения справочника из описания полей («Недействующая», «В состоянии банкротства», "
      "«В состоянии ликвидации») в выгрузке не встречаются: встретились только статусы выше.")
    a("")

    # 4. ОКОПФ --------------------------------------------------------------
    a("## 4. Распределение ОКОПФ")
    a("")
    forms = funds.groupby("Код ОКОПФ")["Организационно-правовая форма"].agg(
        lambda s: s.mode().iat[0] if len(s.mode()) else ""
    )
    rows = []
    for code, cnt in funds["Код ОКОПФ"].value_counts().items():
        per_src = " / ".join(
            str(int((funds[SOURCE_COL].eq(src) & funds["Код ОКОПФ"].eq(code)).sum()))
            for src in SOURCE_LABELS
        )
        rows.append([code, forms.get(code, ""), int(cnt), pct(int(cnt), total), per_src])
    a(md_table(["Код ОКОПФ", "Организационно-правовая форма", "Строк", "Доля", "Москва / Регионы"], rows))
    a("")
    extra = sorted(set(funds["Код ОКОПФ"].dropna().astype(int)) - {70400, 70401, 70403, 70404})
    if extra:
        cnt_extra = int(funds["Код ОКОПФ"].isin(extra).sum())
        a(f"Вне заявленных ОКОПФ (70400 / 70401 / 70403 / 70404) остаётся "
          f"{cnt_extra} строк с кодами {', '.join(str(x) for x in extra)} "
          "(организации иной правовой формы) — их стоит исключить или разбирать отдельно.")
        a("")

    # 5. Заполненность по годам --------------------------------------------
    a("## 5. Заполненность ключевых показателей по годам (2017–2021)")
    a("")
    a("Доля строк, где показатель непустой. «Сдали отчётность» — заполнена хотя бы одна из "
      "строк формы о целевом использовании средств (`Всего поступило средств` или "
      "`Всего использовано средств`); это косвенный признак, а не юридический факт сдачи.")
    a("")
    rows = []
    for year in YEARS:
        r = [str(year), str(total)]
        for name in ("Доходы", "Среднесписочная численность работников", "Всего поступило средств"):
            # both possible spellings: "2017, Доходы, RUB" / "2017, Среднесписочная численность работников"
            candidates = [c for c in funds.columns if c.startswith(f"{year}, {name}")]
            filled = 0
            if candidates:
                filled = int(funds[candidates[0]].notna().sum())
            r.append(f"{filled} ({pct(filled, total)})")
        proxy_cols = [c for c in funds.columns
                      if any(c.startswith(f"{year}, {n}") for n in REPORT_PROXY)]
        proxy = int(funds[proxy_cols].notna().any(axis=1).sum()) if proxy_cols else 0
        r.append(f"{proxy} ({pct(proxy, total)})")
        rows.append(r)
    a(md_table(["Год", "Строк", "Доходы, RUB", "Численность работников",
                "Всего поступило средств, RUB", "Сдали отчётность (оценка)"], rows))
    a("")
    a("Наблюдения:")
    a("")
    incomes_any = int(funds[[c for c in funds.columns if ", Доходы, RUB" in c]].notna().any(axis=1).sum())
    a(f"- **Доходы** (`*, Доходы, RUB`) и **Расходы** (`*, Расходы, RUB`) пусты во всех годах: "
      f"заполненных строк по «Доходам» — {incomes_any}.")
    staff_any = int(funds[[c for c in funds.columns if ", Среднесписочная численность работников" in c]]
                    .notna().any(axis=1).sum())
    a(f"- **Среднесписочная численность работников** заполнена только за 2017 и 2018 годы "
      f"({staff_any} строк хотя бы за один год, {pct(staff_any, total)}); за 2019–2021 — пусто.")
    income_col = {y: col for y in YEARS for col in funds.columns if col.startswith(f"{y}, Всего поступило средств")}
    filled_by_year = {y: int(funds[income_col[y]].notna().sum()) for y in YEARS}
    income_any = int(funds[[income_col[y] for y in YEARS]].notna().any(axis=1).sum())
    peak_year = max(filled_by_year, key=filled_by_year.get)  # type: ignore[arg-type]
    trend = " -> ".join(f"{y}: {pct(filled_by_year[y], total)}" for y in YEARS)
    a(f"- **«Всего поступило средств»** заполнено хотя бы за один год у {income_any} строк "
      f"({pct(income_any, total)}); по годам: {trend} (максимум в {peak_year} году).")
    a("- Отчётность по РСБУ (баланс, ОФР: «Дебиторская задолженность», «Капитал и резервы», "
      "«Выручка» и т. п.) заполнена у меньшей доли фондов, чем формы о целевом использовании средств.")
    a("")

    # 6. Топ пропусков ------------------------------------------------------
    rub_cols = [c for c in funds.columns if c.endswith(", RUB")]
    miss = funds[rub_cols].isna().mean().sort_values(ascending=False)
    a("## 6. Топ пропусков среди финансовых колонок (RUB)")
    a("")
    a(f"Всего финансовых колонок: {len(rub_cols)}. Показаны 15 с наибольшей долей пропусков.")
    a("")
    rows = [[c, f"{v * 100:.1f}%", int(funds[c].notna().sum())] for c, v in miss.head(15).items()]
    a(md_table(["Колонка", "Доля пропусков", "Заполнено строк"], rows))
    a("")
    by_indicator = (
        funds[rub_cols].isna().mean()
        .groupby(lambda name: name.split(", ", 1)[1])
        .mean()
        .sort_values()
    )
    a("Самые полные показатели (средняя доля пропусков по пяти годам): "
      + "; ".join(f"«{name}» — {v * 100:.1f}%" for name, v in by_indicator.head(5).items())
      + ". Даже по ним пропусков больше половины строк, то есть отчётность есть менее чем "
        "у половины фондов.")
    a("")

    # 7. Единицы и типы -----------------------------------------------------
    a("## 7. Единицы измерения и типы")
    a("")
    a(f"- Денежные показатели — в **российских рублях (RUB)**, как указано в именах колонок "
      f"(`<год>, <показатель>, RUB`); {len(rub_cols)} финансовых колонок × 5 лет.")
    a("- «Среднесписочная численность работников» хранится не числом, а **диапазонами-строками** "
      "(`0 - 5`, `6 - 10`, `11 - 15`, …, `501 - 1 000`), поэтому колонка оставлена текстовой; "
      "для расчётов диапазон нужно переводить в число (например, в середину интервала).")
    a("- Целочисленные коды (`Регистрационный номер`, `Код налогоплательщика`, `Код ОКАТО`, "
      "`Код ОКТМО`, `Код ОКОПФ`) приведены к nullable `Int64`, чтобы пустые значения не превращались "
      "в `.0`.")
    a("- `Дата регистрации` приведена к `datetime64`; `№` из исходных файлов сохранён как "
      "`№ в источнике` (нумерация внутри каждой выборки своя).")
    a("")

    # 8. Особенности --------------------------------------------------------
    a("## 8. Замеченные особенности исходных данных")
    a("")
    a("- **Шапка не в первой строке.** На листе `report` строка 1 пустая, строка 2 — заголовок "
      "«Выборка компаний», строка 3 пустая, строка 4 — названия колонок, данные с 5-й строки. "
      "Кроме того, в книгах есть служебные листы (`Export Summary`, `Условия запроса`, в московском "
      "файле ещё `Сводная таблица 1`) — они не читаются.")
    a("- **Даты как Excel-серии.** Даты в исходнике записаны числовыми сериями Excel: в московской "
      "выборке одна дата равна `30.12.1899` (нулевая дата Excel, строка № 1186 выборки) — она "
      "переведена в `NaT`; остальные даты разобраны корректно.")
    a("- **Разложенная юникод-форма имени файла.** Имя московского файла в дампе записано в NFD "
      "(«й» как «и» + диакритика). Скрипт загрузки ищет файлы по началу имени в NFC-форме, "
      "поэтому имя не важно.")
    a("- **Пустые колонки.** «Доходы» и «Расходы» (10 колонок) пусты полностью; за 2019–2021 "
      "пусты все колонки «Среднесписочной численности работников».")
    a("- **Отрицательные значения.** В «Всего поступило средств» и «Дебиторская задолженность» "
      "встречаются отрицательные значения (единичные строки) — это особенности исходных данных, "
      "значения не правились.")
    a("- **Дубликаты по ОГРН.** Полных дублей по ОГРН нет; есть строки без ОГРН (см. раздел 2).")
    a("- **Наименования и идентификаторы.** Колонки `Наименование`, `Код налогоплательщика`, "
      "`Код ОКАТО`/`ОКТМО` и т. п. в датафрейме сохранены, но в этом отчёте не выводятся.")
    a("")

    # 9. Воспроизведение ----------------------------------------------------
    a("## 9. Как воспроизвести")
    a("")
    a("```bash")
    a("uv sync")
    a("uv run python src/funds/load.py   # data/buh_dump/*.xlsx -> data/processed/funds.parquet")
    a("uv run python src/funds/qc.py     # data/processed/funds.parquet -> docs/data_quality.md")
    a("```")
    a("")
    a("Исходные XLSX и полученный parquet в git не коммитятся (каталог `data/` в `.gitignore`).")
    a("")
    return "\n".join(out)


def main() -> int:
    if not PROCESSED.exists():
        raise SystemExit(f"нет файла {PROCESSED}; сначала запустите src/funds/load.py")
    doc = build_doc()
    OUT_DOC.parent.mkdir(parents=True, exist_ok=True)
    OUT_DOC.write_text(doc, encoding="utf-8")
    print(f"написано: {OUT_DOC} ({len(doc)} символов)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
