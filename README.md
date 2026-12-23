# Video breakdown

A video player and annotation tool. Give it a video, even one or two hours long. It finds who speaks, what they say, what they feel, what is on screen and where each scene starts, and puts all of it into one player. You can search it, translate it, question it, correct it, and export it for research.

By [Dr Jihed Jabnoun](#author).

[![The player on an interview: names, objects and emotion on the video, with the transcript and a timeline](docs/images/player.png)](https://jabnoun4070.github.io/video-breakdown/)

## Try it

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jabnoun4070/video-breakdown/blob/main/notebooks/video_breakdown_colab.ipynb)

- **See an example:** the [demo page](https://jabnoun4070.github.io/video-breakdown/) has two finished results in the player, [an interview](https://jabnoun4070.github.io/video-breakdown/cdc/) and [a science fiction film](https://jabnoun4070.github.io/video-breakdown/tears-of-steel/). Nothing to install.
- **Analyse your own video on Colab:** use the button above. You need a Google account and a free Hugging Face token. The form (4B) works on free Colab; the web interface (4A) needs Colab Pro or compute units.
- **Run it on your computer:** see [below](#run-it-on-your-computer). Your videos stay with you.

## In the player

- **People:** the same face is recognised after each camera cut, linked to its voice by its lips, and named from the captions on screen. Each has a card with estimated age and gender.
- **Objects and text:** 365 kinds of objects, and every text on screen, with the times they are visible. Choose one to follow it.
- **Scenes:** chapters, a summary, key moments, and what happens in each scene, written by a vision-language model.
- **Subtitles in 16 other languages**, alone or with the original.
- **Search** over speech, translations, scenes, objects, text on screen and sounds.
- **Play only** one person, the key moments, the lines you filtered, or everything but the silence.
- **Models side by side:** run several emotion models, then switch between them or change their weights. Every label follows at once.
- **Corrections:** fix the text, speaker and emotion of each line from the keyboard. After five lines, a table shows how often each model agrees with you.
- **Ask** a question about the video or about the moment you are watching (needs the web interface and a graphics card).

## Files

| File | Content |
|---|---|
| `timeline.html` | The player. It opens without a server, next to the video. |
| `sentences.csv` | One row per sentence: turn, speaker, name, times, text, sounds, emotion from the words, the voice, the face and all together, each compared model, translations |
| `speakers.csv`, `people.csv` | Speaking time, estimated age and gender; time on screen, name, linked voice |
| `scenes.csv`, `objects.csv`, `text_on_screen.csv`, `sounds.csv` | What happens, and when |
| `subtitles/` | SRT and WebVTT, original and translated |
| `elan.eaf` | The same annotations for [ELAN](https://archive.mpi.nl/tla/elan) |
| `faces.csv`, `faces/`, `scenes/` | Every detected face with its picture, and pictures of each scene |
| `result.json` | Everything, including word times and all scores |

## How it works

1. **Transcript and speakers:** [WhisperX](https://github.com/m-bain/whisperX), with pyannote for the speakers. The whole recording is processed at once, so Speaker 1 stays Speaker 1.
2. **Sentences and turns:** words are regrouped into sentences that never mix two speakers. A sentence cut in one breath goes to the person heard in most of its words, and a word stretched over a silence is shortened to its spoken part. Speaker detection is weak on short sentences, so these get a second check: they are compared with a model of each voice, made from that person's long sentences in the same video.
3. **Emotions:** a text model and a voice model, then a weighted average. When no emotion clearly wins, the answer is "Uncertain". A sentence of one or two words is read together with its neighbour.
4. **Sounds:** [ATST-Frame](https://github.com/fschmid56/PretrainedSED) listens to the original recording and scores 447 kinds of sound every 40 ms. 35 tags are kept, such as `[LAUGH]`, `[SNEEZE]`, `[SIGH]`, `[SCREAM]`, `[KNOCK]` and `[DOOR SLAM]`. Each goes between the two words where it happens.
5. **Music:** where there is music, the voice is separated from it with Hybrid Demucs. The cleaned voice is used for the voice emotion, the age and the gender. The transcript keeps the original sound, because cleaning often makes Whisper worse ([study 1](https://arxiv.org/abs/2512.17562), [study 2](https://arxiv.org/abs/2603.04710)). `--transcribe-cleaned` changes that.
6. **Age and gender:** estimated once per speaker, from up to 12 of their sentences where nobody else talks.
7. **Faces:** YuNet, MTCNN, OpenCV's DNN detector, or two together. Boxes are linked into tracks that end when the camera cuts.
8. **People:** the tracks are grouped with FaceNet, and two faces seen together are never the same person. [LR-ASD](https://github.com/Junhua-Liao/LR-ASD) compares each mouth with the sound. When a voice clearly belongs to a face, that link corrects the speaker of other sentences.
9. **Picture:** [D-FINE](https://github.com/Peterande/D-FINE) finds the objects, twice per second. [RapidOCR](https://github.com/RapidAI/RapidOCR) reads the screen when it changes. Similar shots that follow each other are joined into scenes.
10. **Words about the video:** [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) sees up to four pictures of each scene and what was said, and writes the descriptions, the chapters, the summary and the translations.

The pictures are read in one pass beside the steps that listen, because that mostly uses the processor while they use the graphics card. Each finished step is saved, so a stopped run goes on where it was, and changing a threshold does not run the models again.

## Run it on Google Colab

Open `notebooks/video_breakdown_colab.ipynb` in Colab, choose a GPU (L4 with Colab Pro, T4 works too) and follow the steps. The web interface needs Colab Pro or compute units; the form works on free Colab. The packages have fixed versions (`notebooks/requirements-colab.txt`), so updates in Colab do not break it. Videos, finished steps and results can stay in your Google Drive.

## Run it on your computer

You need Python 3.10 to 3.13 and [ffmpeg](https://ffmpeg.org/download.html). An NVIDIA GPU is strongly recommended for the transcript.

```bash
pip install -e ".[speech]"
pip install --no-deps facenet-pytorch rapidocr-onnxruntime   # people, MTCNN, and text on screen
```

Finding speakers needs a free Hugging Face token. Accept the conditions of [speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1), create a read token, and set it:

```bash
export HF_TOKEN=your_token        # Windows PowerShell: $env:HF_TOKEN="your_token"
```

Then open the web interface, or use the command line:

```bash
video-breakdown serve
video-breakdown run interview.mp4 --num-speakers 2 --detector yunet --detect-fps 5 --crop-fps 1
```

`video-breakdown run --help` lists every setting. `--cache` keeps the finished steps in another folder, and `--zip` saves everything in one file. The interface has no login, so do not open it to the internet.

## Use other models

The lists on the start page can be extended in `video_breakdown/models.py`. `--text-model`, `--audio-model` and `--face-model` accept any Hugging Face classification model whose labels are emotion names (`joy`, `happy` and `hap` are all understood), or several with commas. `--asr-model` accepts the names that faster-whisper knows. The emotion models used by default are in English.

## How well the sounds are found

`tools/check_sounds.py` drops ESC-50 recordings between synthetic spoken sentences. These 24 recordings of each sound were not used to set the thresholds:

| Sound | Found | | Sound | Found |
|---|---|---|---|---|
| Laugh | 23 of 24 | | Applause | 20 of 24 |
| Cough | 23 of 24 | | Siren | 12 of 24 |
| Dog | 22 of 24 | | Sneeze | 11 of 24 |
| Knock | 21 of 24 | | Baby crying | 7 of 24 |
| Breaking glass | 21 of 24 | | Footsteps | 7 of 24 |
| | | | Snoring | 6 of 24 |
| | | | Creaking door | 4 of 24 |

There were no false tags during the spoken sentences, but these were synthetic and clean: expect some in real videos. The other tags, such as sigh, scream and door slam, and the detection of music have not been measured.

## Known limits

- **A door has no direction.** The model hears a door, a slam, a knock or a creak, but cannot tell opening from closing.
- **"Who laughed" is a guess.** A sound inside one person's sentence is given to that person.
- **Age and gender are guesses from the voice.** The model's authors [report](https://arxiv.org/abs/2306.16962) an average age error of 7 to 11 years and at least 91% correct genders. Gender here means how the voice sounds to the model, not who the person is.

- **The emotion models are the weak part.** Used alone on the MELD test set, the default text model reaches a weighted F1 of 59.4 and the default voice model 13.1 (see the [EGCAF model card](https://huggingface.co/jihedjabnoun/egcaf-meld)). This is why the words weigh the most. The weights were set by hand, not tuned.
- **Confidence is a model score, not a probability of being right.** It is not calibrated.
- **People, lips and names were checked on little material.** On 93 face tracks of *Tears of Steel* labelled by eye, 7 characters became 8 groups. On a two-minute interview, all 28 sentences got the right speaker, but the rules were adjusted on that same interview.
- **What the language model writes can be wrong**, and so can its translations. They have not been evaluated.
- **Names come from captions and from "I'm ...".** Check them: a caption can be about somebody else.
- **Speakers can be confused** when people talk at the same time or say only a word or two.
- Emotion recognition reads expressions, not feelings. Do not use it to judge, hire or monitor people.

Face images and voices are personal data. Get people's agreement before you analyse or share their videos.

## Next

- Split and join sentences in the player, and add own labels
- Export highlights as a video
- Agreement between two people who correct the same video

## Development

```bash
pip install -e ".[speech,test]"
pytest
python tools/make_demo.py    # a cartoon to work on the player without any model, in results/cartoon/
```

To make an example page for `docs/`, check that you may publish the video, then run this, or the last cells of the Colab notebook:

```bash
python tools/publish_result.py results/my-video --title "Interview" --note "Source and licence of the video. Labels are model guesses." --height 480 -o docs/my-video
```

To publish the demo, turn on GitHub Pages for the `docs` folder of the main branch.

## Author

**Dr Jihed Jabnoun**, researcher and lecturer in computer science, working on emotion recognition from text, speech and faces. Research Laboratory in Algebra, Numbers Theory and Intelligent Systems (RLANTS), Faculty of Sciences of Monastir, University of Monastir, Tunisia.

[jihed.jabnoun@fsm.u-monastir.tn](mailto:jihed.jabnoun@fsm.u-monastir.tn) | [Hugging Face](https://huggingface.co/jihedjabnoun) | [ORCID 0000-0002-7546-9167](https://orcid.org/0000-0002-7546-9167)

## Licence

The videos of the examples are not part of the MIT licence: the interview is by the CDC, public domain, and *Tears of Steel* is (CC) Blender Foundation | mango.blender.org, CC BY 3.0.


MIT. The bundled YuNet face detector is also under MIT (`video_breakdown/models/LICENSE-yunet.txt`). The sound detector and the lip model are under MIT too (`LICENSE-pretrained-sed.txt`, `LICENSE-lr-asd.txt`). The other models are downloaded when needed and keep their own licences. One voice emotion model in the list (WavLM, Odyssey 2024) runs code written by its authors, at a fixed version. Three need care outside research: the FaceNet weights were trained on the VGGFace2 face dataset, the age and gender model is for non-commercial use only (CC BY-NC-SA 4.0), and the voice separation model was trained partly on the MUSDB18 music dataset, so check its terms.
