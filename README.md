*This project has been created as part of the 42 curriculum by `sshadrin`.*

# RAG against the machine

## Description

In this project, we will work with a RAG system, or more precisely, we will build one from scratch using Python.

- **Data sources** — In this example, we will work only with documents (Markdown files and Python files). In general,
  the system can support other formats as well, but we first need to write handlers for them so that we can work with
  those formats.

- **Chunker** — Text splitting into chunks. My Minecraft analogy actually works quite well here. In the game world, the
  entire world is also divided into chunks, each 16 by 16 blocks. This is necessary to split one huge world into smaller
  parts.

  The same idea applies here. We have one large file. For example, one file can contain anything from a couple of lines
  of information to the complete documentation for an entire project. It might not be very convenient, but we have to
  work with it.

  So, we have a file and need to split it into smaller parts called chunks. By default, one chunk should not exceed
  2,000 characters. It can be smaller, but it should not be larger.

  The main problem is the LLM's context window. A model cannot handle millions or billions of characters in its context
  window. That is why we need to adapt our RAG system to work with an LLM.

- **Embedding model** — Now we need to convert our chunks into embeddings (numerical vectors). This is necessary so that
  the system can process the text we give it. A computer does not understand words, concepts, expressions, feelings,
  emotions, and everything else in the same way humans do. So, we convert the text into numbers.

- **Databases and indexes** — We have collected all this data, and now we need a way to store and work with it. BM25
  comes to the rescue, at least when it comes to searching our database.

    - **BM25** — This is an algorithm specifically designed to find relevance. IMPORTANT: it measures relevance, not
      popularity. These concepts are often confused, and I made the same mistake.

        - The algorithm itself is quite simple, at least until you look at the code.

          **Word rarity:** The basic idea is simple: we search the document for words that appear in the prompt. That is
          not quite all, though. The algorithm also looks for rare words. Words that appear less often are more relevant
          to the algorithm. This helps avoid giving too much importance to common words such as “a”, “the”, and other
          words that do not carry much useful information.

        - **Word frequency in a document:** The more often a word appears in a document, the higher its score. However,
          the increase slows down. For example, 20 occurrences of a word will not give four times as many points as 5
          occurrences; they will only add a little more. This prevents a document from getting an artificially high
          score by repeating the same word many times.

          ```
          By the way, this problem originally appeared in web search engines. In the past, to get a higher position in search results, a page needed to contain many mentions of relevant words. Some clever developers took advantage of this by adding blocks of text that were not displayed on the page.
    
          For example, a normal page could have ten times more text added to it, but that extra text would be hidden. The search engine would then think that the page contained many important words and would move it to the top of the results. Back then, there were no AI systems or smart algorithms like the ones we have today.
          ```

        - **Document length** — The score also takes the document's length into account and compares it with the average
          document length in the collection. A short text containing an exact definition can be considered more relevant
          than a long article in which the word may have appeared by chance.

      After the algorithm has identified where the search terms appear, we build the index. We now have a structure that
      knows what is stored where and how everything is connected.

      Instead of building this structure every time, we take the structure that already exists and save it to a file. We
      serialize it in binary format. (I do not know why this is done this way. I just followed what others do, so do not
      blame me.)

- **LLM (generator)** — This is the AI that will work with the structure we created earlier. When everything is ready,
  we send the LLM only a few relevant results retrieved by the RAG system.

And then we wait for the AI's answer. Basically, this is one part of *Call Me Maybe*, and I am tired of writing now.

## Instructions

RAG over the vLLM codebase.

I have provided only an example. If something is unclear, you can ask the person on your right. If they do not know, ask
the person on your left. And if they do not know either, you have Google.

Although you will probably ask an AI first, won't you?

*Are you even reading this?*

#### Set location HF_HOME

The first `answer` / `answer_dataset` run downloads Qwen/Qwen3-0.6B or another LLM (about 1.5 GB). If your home
directory is small, choose a larger cache location before running:

```bash
export HF_HOME=${HOME}/goinfre/hf_cache
```

#### Usage:

Options must be written like this.
Example:

```bash
--dir data/dataset/dir.json
```

```bash
uv run python -m src <command> [options]
```

There is also an option to run it directly from **bash**:

```bash
ARGS='<command> [options]'
make run ARGS
```

For start "server", you can use command (This is bonus part)
``` bash
make run serve
```

Or

``` bash
uv run python -m src serve
```

This is examples for can we run server and how test.
and we can run from terminal with command `curl` or we can open url in brouser,
In Brouser there is a web interface, where we can all check.

``` bash
uv run python -m src serve

curl http://127.0.0.1:8000/status

curl -X POST http://127.0.0.1:8000/search -H "Content-Type: application/json" \
  -d '{"query": "How to configure OpenAI server?", "k": 5}'

curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How to configure OpenAI server?", "k": 5}'
```

And basically, everything else should be ready for testing.

## Resources

[Fire](https://github.com/google/python-fire)

[RegEx](https://regex101.com/)

[MB25 Youtube](https://www.youtube.com/watch?v=ysvpxiPAHLg)
[MB25 Youtube - AI](https://www.youtube.com/watch?v=edc_xPTL7Vk)
[BM25 Github](https://github.com/dorianbrown/rank_bm25/blob/master/rank_bm25.py)

#### Any required additions will be explicitly listed below.

## System architecture:

Describe your RAG pipeline components and how they interact

- **Data loading** — This part loads all the data that the system will work with. For example, my system, and probably
  most other systems, has a function that takes the path to a directory. It then recursively goes through all
  directories and searches for files. After finding them, we need to filter the results depending on the requirements of
  the RAG system. In my assignment, I need to process `.md` and `.py` files. More professional RAG systems probably
  support a wider range of file formats.

- **Chunking** — Next, the files are split into chunks. More precisely, we take each file and divide it into smaller
  parts so that we have manageable sections to search through.

- **Embedding model** — We need to convert our text into values that the system can process, so that the LLM can later
  work with the information. I mentioned this earlier as well.

- **Vector database** — This is necessary so that we do not have to send the entire text to the LLM. Instead, we provide
  only the pieces that contain information related to the prompt. In my case, this search can be performed using BM25,
  but there are other ways to search through text as well.

- **Prompt construction** — This means combining all the information we found with the user's prompt, so that the LLM
  knows what it needs to look for and can answer later. We also include a system prompt that defines what the model is
  allowed to do and how it should do it.

  You can compare this to parents and children: a parent guides a child's actions, even though the child can do many
  things independently. Some guidance is still needed because the user may not know exactly what to ask or how to ask
  it. The system prompt provides that guidance.

- **Generator** — Finally, all the information is sent to the LLM. It uses that information to understand the context
  and generate the requested result.

## Chunking strategy:

Explain your approach to document segmentation

- **Segmentation for `.md` (Markdown) files**

  I use a fairly standard approach: I work with Markdown headings. There are six heading levels, and I use them as the
  main structure for dividing the document.

  I also handle code separately. When a code section is found, it becomes its own group and is separated from the
  surrounding text. The first step is to identify and organize the different parts of the document so that there is a
  structure to work with.

  Then I try to fit the content within the maximum chunk size. The function first tries to take the full context. If
  that does not work, it tries to split the content by lines. If that still does not work, it splits the content word by
  word, even if that means cutting it quite aggressively.

- **Segmentation for Python files** works in a similar way, but there we work with functions. With this approach, I
  almost wish that Python had the same rule as C, where we were made to keep functions to 25 lines.

## Retrieval method:

Detail the retrieval algorithm and ranking mechanism

- To retrieve relevant information, I use the **BM25 (Best Matching 25)** algorithm.
- BM25 is a lexical retrieval algorithm that evaluates how relevant text is to a search query.

- **TF (Term Frequency)** determines how many times a term from the search query appears in a specific text chunk.
  However, as the frequency of a word increases, each additional occurrence contributes less to the score.

    - **Lexical retrieval** is a search method that finds information by matching exact words or phrases from the query.

- **IDF (Inverse Document Frequency)** evaluates how important a term is across the entire document collection. Rare
  words receive a higher weight because they can help distinguish relevant documents from the others.

- **Document Length Normalization** takes the document length and the average document length in the collection into
  account. This prevents longer documents from having an unfair advantage.

- Based on these factors, BM25 calculates a numerical relevance score for each text chunk.
- After calculating the scores, the system sorts the results in descending order of BM25 score. Chunks with higher
  scores are considered more relevant to the search query.
- The system then selects the Top-K results and passes them to the next stage of the RAG pipeline.

## Performance analysis:

Discuss recall@k scores and system performance

- To check the performance of my RAG system, I look at two things: how well the system finds the information I need and
  how long the search takes.

### Recall@K

- Recall@K shows how many relevant chunks the system finds among the first K results.
- For example, if there are 10 relevant chunks for a query and the system finds 3 of them among the first 5 results,
  then Recall@5 is 30%.
- To measure this, I need test queries for which I already know which chunks should be found.

### Search performance

- I also check how long the system takes to run.

- I focus mainly on two operations:
    - **Indexing time:** how long it takes to process and index the documents.
    - **Retrieval time:** how long it takes to find relevant chunks using BM25.

This makes it possible to evaluate not only the quality of the search, but also the speed of the system.

## Design decisions:

Explain key implementation choices

The project consists of two main parts:

1. Building the RAG system itself, including parsing all the files and converting the text into embeddings.
2. Passing data from the RAG system to the LLM so that it can use the context to generate the answer we need.

These examples were described above in the **Description** section.

## Challenges faced:

Document difficulties encountered and solutions

Apart from the fact that the whole project felt like a challenge, the main difficulty was figuring out how to split
files into chunks, how to identify where each chunk came from, and what information the LLM actually needed.

I could say that AI saved me here, because it was AI that suggested the solution. In the end, the whole file was split
into parts of around 2,000 characters, or something like that.

In short, it was a chunking problem: take the whole file and simply divide it into smaller parts.

## Example usage:

Provide clear examples of running your system

### Notes

#### tqdm - A library for visually displaying a progress bar

```python
import re

if __name__ == "__main__":
    text = " dog 123 World cat"

    result = re.search(r"\s+", text)

    print(f"'{result.group()}'")
```

### RegEx

`.`  - (a.c) Any characters except `\n`

`\d` - (\d+) Number 0-9

`\D` - (\D+) Not numbers

`\w` - (\w+) Letter, number or _

`\W` - (\W+) Not `\w`

`\s` - (\s+) Space character

`\S` - (\S+) Not space

`^`  - (^Hello) Beginning of line

`$`  - (World$) End of line

`*`      - (a*)       0 or more repetitions

`+`      - (a+)       1 or more repetitions

`?`      - (a?)       0 or 1 repetition

`{3}`    - (\d{3})    exactly 3 repetitions

`{2, 5}` - (\d{2, 5}) from 2 to 5 repetitions

`{2, }`  - (\d{2, })  2 or more repetitions

`?<=`    - (?<=...)   Look behind

`?=`     - (?=...)    Look ahead

#### Main methods

`.match()`     - Checks for a match at the beginning of the string

`.search()`    - Searches for a match anywhere in the string

`.fullmatch()` - Requires a match of the entire string

`.findall()`   - Returns all matches

`.sub()`       - Replaces the matches found

`.split()`     - Splits a string according to a pattern

`.compile()`   - Compiles a pattern so it can be reused

# Russian version - Origin

*This project has been created as part of the 42 curriculum by `sshadrin`.*

# RAG against the machine

## Description

В данном проекте мы будем работать с RAG системой,
а точнее создание её с полного нуля на пайтон.

- Источники данных - в данном примере мы будем работать только с документами (Markdown file и так же пайтон файлами),
  в общем система может подерживать и другие различные форматы но изначально для них необходимо написать обработчики,
  что бы с ними можно работать.

- Чанкер - (нарезка текста на чанки) - моя аналогия с игрой майнкрафт как очень подходит кстати,
  в игровой вселеной тоже весь мир состоит из так называемых чанков, 16 на 16 блоков,
  это необходимо что бы разделить один огромный мир на части поменьше.
  так и в нашем случае у нас есть один огромный файл к примеру,
  в одном масле может содержаться от пару строк информации до полной покументации о всём проекте,
  да это возможно будет не особо удобно но нам нужно просто это принять,
  и так у нас есть файл и нам нужно разделить этот файл на части поменьше, так называемые чанки,
  по умолчанию чанк не должен привышать более 2000 символов на 1 чанк, да мы можем сделать меньше но привышать не нужно.
  так как сама проблема заключаеться в контекстном окне ЛЛМ,
  что можель не может подерживать милионы или милиарды символов в в контекстном окне,
  и для этого нам нужно адаптировать нашу RAG систему к ЛЛМ.

- Модель векторизации (embedding-модель) - Теперь нам необходимо преобразовать наши чанки в эмбеддинги (числовой
  вектор).
  это необходимо что система смогла понять что бы говорим,
  так как система не может понимать слова и понятия как люди могут понимать выражения, чувства, эмоции,
  и всё оставльно. По этому просто переводим в числа.

- Базы данных и индексы - и так к примеру мы всё это получили и теперь же нужно как-то это всё сохранить и
  манипулировать.
  На помощь нам идёт BM25 ну по крайне мере он нам обеспечит поиск в нашей базе.

    - BM25 - это алгоритм который специально изобрели для поиска релевантности, ВАЖНО, не популярности, так как это
      частая путаница между понятиями, и даже у меня она появилась.
        - Алгоритм по сути работает довольно просто, ну по крайне мере если не смотреть на код.
          Редкость слова: Суть проста в документе мы ищем слова с упоминанием из промпта, ну вот и всё.
          Ну ладно вообще сам алгоритм ищет редкие слова,
          то есть те слова которые реже встречаються они будут более релевантными для алгоритма,
          это было сделанно что бы избежать популярных преставок в словах,
          таких как (а или зе и других прочих которые не несут особой важности).

        - Частота слова в документе: Чем чаще слово встречаеться в документе, тем выше бал. Но рост замедляеться: к
          примеру 20 повторений слова дадут не в 4 раза больше очков, чем 5, а лишь немного прибавят. Это защита от
          спама повторений.

        ```
            Кстате это пошло изначально из веб браузера, ранее что бы пробиться на высшие строчки по поиску,
            необходимо было давать много разных упоминаний или слов, так некоторые хитрие разработчики,
            добавляли куски текста который просто не отображался,
            к примеру есть самая обычная страница но добавляли ещё в раз 10 больше другого текста,
            но скрывали этот текст,
            и иза этого поисковая система думала что на этой страницы очень много важных слов и необходимых,
            и сразу же продвигала в топ, да ранее небыло ИИ или умных алгоритмов
        ```

        - Длина документа - Оценка сравнивает длину документа со средней длиной во всей коллекции. Короткий текст с
          точным определением будет ценится выше длиной статьи, где слово могло попасть случайно.

      И вот затем когда мы выполнили алгоритм для определение где упоминания,
      мы производим индексацию, и теперь у нас есть структура которая знает что где и как это работает.
      И теперь что бы не производить это каждый раз мы берём саму структуру которая у нас -
      существует и сохраняем всё струкруту от класса прямо в файл -
      и делаем его бинарным (не знаю почему так, я сделал как и другие, меня незачто винить)

- LLM (генератор) и вот сама ИИ которая уже будет работать со всей структурой,
  которую мы ранее создали, теперь когда мы готовы приступить, нам нужно загрузить в LLM,
  только несколько релевантных ответов от RAG системы.

Ну и затем ждём ответ от ИИ, короче это по сути часть от Call Me Maybe и я устал уже писать.

## Instructions

RAG over the vLLM codebase.

Я привёл только пример,
если что-то не понятно ты можешь обратиться к соседу с права если он не знает,
тогда слева, нуу и если он не знает, у тебя есть гугл,
Хотя ты наверное самым первом делом спросишь у ИИ или я не прав ? *А ты вообще это читаешь ?*

#### Set location HF_HOME

The first `answer` / `answer_dataset` run downloads Qwen/Qwen3-0.6B or other LLM's (about 1.5 GB).
If your home directory is small, choose a bigger cache location before running:

``` bash
export HF_HOME=${HOME}/goinfre/hf_cache
```

#### Usage:

options - нужно писать вот так.
пример:

```
--dir data/dataset/dir.json
```

``` bash
uv run python -m src <command> [options]
```

Так же есть вариант запускать напрямую из **bash**

``` bash
ARGS='<command> [options]'
make run ARGS
```

и всё остальное по сути должно предоставлять на проверки.

## Resources

[Fire](https://github.com/google/python-fire)

[RegEx](https://regex101.com/)

[MB25 Youtube](https://www.youtube.com/watch?v=ysvpxiPAHLg)
[MB25 Youtube - AI](https://www.youtube.com/watch?v=edc_xPTL7Vk)
[BM25 Github](https://github.com/dorianbrown/rank_bm25/blob/master/rank_bm25.py)

#### Any required additions will be explicitly listed below.

## System architecture:

    Describe your RAG pipeline components and how they interact

- Загрузка данных - В этой части нужно загрузкить все данные с которыми система будет взаимодействовать,
  к примеру у меня и я предпологаю у всех других системах, существует функция,
  которая принимает путь к определёной дериктории,
  и затем рекурсивным подходом обходит все дериктории и ищет все всевозможные файлы,
  и затем после поиска нам необходимо отфельтровать, смотря у кого какой RAG система,
  так как у меня в задании нужно обработать .md и .py файлы,
  вероятно у более профисиональных RAG системах, более расширеный набор файловой системы.

- Разбиение на чанки - теперь происходит разбиение файлов на чанки,
  а точнее каждый файл мы берём и разбиваем на части,
  что бы получить урегулированную область что бы сделать поиск в ней.

- Модель эмбедингов - нужно преобразовать наш текст в читаемые значения для самой системы,
  что бы ллм в будущем смогла определить что означает каждое слово,
  я упоминал это ранее так же.

- Векторная база данных - это необхомо что мы мы не передавали весь текст в ЛЛм -
  а давали только куски в котором будут встречаться нужные части из нашего промпта,
  алгоритм можно выполнить с помощью BM25 как в моём случае, но есть и так же другие способы поиска в тексте.

- Сборка промпта - это подрузумивает, что бы сложить все всю найденную информаци + наш промпт что бы ЛЛМ смогла в
  последствие ответить,
  и значала что ей нужно искать, и так же системный промпт, что разработчики разрешают ей делать,
  и как она это должна делать, то есть есть аналогия родителей и детей,
  когда родитель контролирует шаги своего ребёнка, хотя и ребёнок сам всё может делать сам,
  но постоянный контроль нужен, потому что пользователь сам так же не знает что ему нужно сказать и как это делать,
  а родитель как более старший и более умнение сможет коректировать.

- Генератор - в конечном итоге всю информацию нужно передать в саму ЛЛМ,
  она уже и будет понимать полный смысл и будет отдавать что от неё хотят, и будет генерировать результат.

## Chunking strategy:

    Explain your approach to document segmentation

    - Сегментация для .md (Markdown)
        Наверное это стандартный подход, когда мы берём и работаем с заголовками,
        их в Markdown формате всего 6, и по ним я ориентируюсь, так сказать главные направляющие,
        и затем работа через код, то есть если нашли участок с кодом то это отдельная група,
        и её нужно отдельно отделить, то есть для начала вообще разметить что бы от чего-то оталкиваться.

        Затем идёт усреднение до максимального значения,
        функция изначально пытаеться взять полный контекст но если не получаеться она пытаеться брать это по строкам,
        а если это не получаеться то уже идём по каждому слову, и нагло вырезаем его.

    - Сегментация для пайтон файла происходит подобным образом,
        только там мы работаем через функции,
        в данном подходе я обожал бы что в языке С нас заставляли писать функции по 25 строк.

## Retrieval method:

    Detail the retrieval algorithm and ranking mechanism

- Для поиска релевантной информации я использую илгоритм BM25 (Best Matching 25).
- BM25 - это алгоритм лексического поиска, который оценивает релевантность текста относительно иоискового запроса.

- TF - определяет сколько раз термин из поискового запроса встречается в конкретном текстовом фрагменте.
  При этом увелечение частоты слова постепенно уменьшает дополнительный вклад каждого нового повторения.

    - Лексический поиск - это метод поиска информации по точному совпадению слов или фраз из запроса.

- Inverse Document Frequency (IDF):
  оценивает важность термина относительно всей коллекции документов.
  Редкие слова получают больший вес, поскольку они могут лучше отличать релевантные документы от остальных.

- Document Length Normalization:
  учитывает длину документа и среднюю длину документов в коллекции.
  Это позволяет избежать несправедливого преимущества длинных документов.

- На основании этих факторов BM25 вычисляет числовую оценку (relevance score) для каждого текстового фрагмента.
- После вычисления оценок система сортирует результаты в порядке убывания BM25 score.
  Фрагменты с наибольшими оценками считаются наиболее релевантными поисковому запросу.
- Затем выбираются Top-K результатов, которые передаются на следующий этап RAG pipeline.

## Performance analysis:

    Discuss recall@k scores and system performance

- Для проверки производительности моей RAG-системы я рассматриваю две вещи: насколько хорошо система находит нужную
  информацию и сколько времени занимает поиск.

### Recall@K

- Recall@K показывает, сколько релевантных chunks система нашла среди первых K результатов.
- Например, если для запроса существует 10 релевантных chunks,
  а среди первых 5 результатов система нашла 3 из них, то Recall@5 будет равен 30%.
- Для проверки этой метрики мне нужны тестовые запросы, для которых я заранее знаю, какие chunks должны быть найдены.

### Search performance

- Также я проверяю, сколько времени занимает работа системы.

- Основное внимание уделяется двум операциям:
    - Indexing time - сколько времени занимает обработка и индексация документов.
    - Retrieval time - сколько времени занимает поиск релевантных chunks с помощью BM25.

С помощью этого можно оценить не только качество поиска, но и скорость работы системы.

## Design decisions:

    Explain key implementation choices

    Проект состоит из двух решений: 

1. Написание самой RAG, а точнее парсинг всей файлов и преобразование в эмбединги.
2. Передача данных из RAG в ЛЛМ, что бы она на основе контекста смогла дать ответ который нам необходим.

    Эти премеры были разобранны выше в Description

## Challenges faced:

    Document difficulties encountered and solutions

    Ну если не считать что весь проект считался трудностью,
    то в крации была проблема как делить файлы на части 
    и как узнать откуда какая часть, и что вообще необходимо для ЛЛМ

    можно бы сказать что ИИ затащил, потому что и решение он же мне и предложил,
    а так весь файл был делён на части которое нам упоминали как 2000 символов, нуу или что-то такого.
    Короче чанкинг, что берём весь файл и просто делим на части.

## Example usage:

    Provide clear examples of running your system

### Notes

#### tqdm - A library for visually displaying a progress bar

``` python
import re

if __name__ == "__main__":
    text = " dog 123 World cat"

    result = re.search(r"\s+", text)

    print(f"'{result.group()}'")
```

### RegEx

`.`  - (a.c) Any characters except \n

`\d` - (\d+) Number 0-9

`\D` - (\D+) Not numbers

`\w` - (\w+) Letter, number or _

`\W` - (\W+) Not \w

`\s` - (\s+) Space character

`\S` - (\S+) Not space character

`^`  - (^Hello) Begin Line

`$`  - (World$) Eng Line

`*`      - (a*)       0 or more repeats

`+`      - (a+)       1 or more repeats

`?`      - (a?)       0 or 1 repeat

`{3}`    - (\d{3})    only 3 repeat

`{2, 5}` - (\d{2, 5}) From 2 until 5 repeats

`{2, }`  - (\d{2, })  From 2 or more repeats

`?<=`    - (?<=...)   Look back

`?=`     - (?=...)    Look forward

#### Main methods

.match()     - Check for a match at the beginning of the string(Проверить совпадение с начала строки)

.search()    - Searches for a match anywhere (Ищет совпадение где угодно)

.fullmatch() - Requires a match of the entire string (Требует совпадения всей строки)

.findall()   - Returns all matches (Возвращает все совпадения)

.sub()       - Replaces the matches found (Заменяет найденные совпадения)

.split()     - Splits the string according to a pattern (Разделяет строку по шаблону)

.compile()   - A pattern that can be reused (Шаблон который можно использовать повторно)