# Влияние расположения адаптеров LoRA на качество тематической классификации на русском и татарском языках

[![Build article PDF](https://github.com/AlexxxGorin/misis-article-latex/actions/workflows/build.yml/badge.svg)](https://github.com/AlexxxGorin/misis-article-latex/actions/workflows/build.yml)

**[Читать статью в PDF](article.pdf)** · [Исходный текст](article.md) · [LaTeX](article.tex) · [Черновик для Хабра](habr/article.md)


Статья для курса научного письма НИТУ «МИСиС». Автор — А. О. Горин, кафедра инженерной кибернетики НИТУ «МИСиС». Научный руководитель — И. И. Пионтковская.

В статье сопоставлены три варианта размещения адаптеров LoRA при обучении на татарской Википедии после классификации русских предложений из набора [SIB-200](https://huggingface.co/datasets/Davlan/sib200). При скорости 0,00002 и 1024 шагах ни одно размещение LoRA не повысило среднюю F-меру на татарском языке. Наименьшее снижение составило 1,32 процентного пункта при адаптации верхних блоков.

[Протокол обучения](experiments/tatar_lora/README.md) · [Сводные результаты](experiments/tatar_lora/results/summary.json) · [Предсказания](experiments/tatar_lora/results/predictions.json)

## Сборка статьи

Редактируйте `article.md`. Команда `make article` запускает генератор LaTeX и два прохода XeLaTeX. Результат сохраняется в `build/article.pdf`. Для сборки нужны Python 3.9 или новее, XeLaTeX с поддержкой русского языка и шрифты Times New Roman либо Liberation. Перечень пакетов для Ubuntu приведён в [сценарии GitHub Actions](.github/workflows/build.yml).

Вариант сборки с Tectonic из корня репозитория

```bash
python3 scripts/render_article.py
tectonic article.tex
```

Эта команда обновляет `article.pdf` в корне. Готовый рисунок входит в репозиторий. Чтобы заново построить его из сохранённых результатов, установите Matplotlib и выполните `python3 scripts/plot_transfer.py`.

GitHub Actions собирает PDF при обновлении репозитория. Файл доступен в артефакте `article-pdf` успешного запуска.

Оформление основано на [шаблоне НИТУ «МИСиС»](https://github.com/sadekovlar/misis-article-latex). Класс `misisarticle.cls` распространяется под LPPL 1.3c и сохранён без изменений.
