# Влияние расположения LoRA на перенос классификации с русского на татарский

[![Build article PDF](https://github.com/AlexxxGorin/misis-article-latex/actions/workflows/build.yml/badge.svg)](https://github.com/AlexxxGorin/misis-article-latex/actions/workflows/build.yml)

**[Читать статью в PDF](article.pdf)** · [Исходный текст](article.md) · [LaTeX](article.tex) · [Черновик для Хабра](habr/article.md)


Статья для курса научного письма НИТУ «МИСиС». Автор — Горин Александр Олегович; научный руководитель — И. И. Пионтковская.

Статья содержит диагностику замороженных Llama и Qwen и результаты переноса тематической классификации с русского на татарский. Сравнение LoRA выполнено на Qwen3-0.6B-Base с одним общим исходным checkpoint. [Код и параметры эксперимента](experiments/tatar_lora/README.md) · [Результаты и интервалы](experiments/tatar_lora/results/summary.json)

## Сборка

Исходный текст — `article.md`. Команда `python3 scripts/render_article.py` создаёт `article.tex`. Для локальной сборки нужны XeLaTeX и пакеты класса `misisarticle.cls`:

```bash
python3 scripts/render_article.py
mkdir -p build
xelatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build article.tex
xelatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build article.tex
```

Проверенный PDF также сохранён в корне: `article.pdf`. Состояние облачной сборки показано значком выше. PDF каждого успешного запуска доступен в разделе Actions → Build article PDF → Artifacts → article-pdf.

PDF сборки: `build/article.pdf`. GitHub Actions выполняет ту же сборку при push, pull request и ручном запуске; PDF доступен как артефакт `article-pdf` соответствующего запуска.

Оформление основано на [шаблоне НИТУ «МИСиС»](https://github.com/sadekovlar/misis-article-latex). Репозиторий является форком шаблона; исходные `misisarticle.cls` и `LICENSE` сохранены. Класс распространяется под LPPL 1.3c.
