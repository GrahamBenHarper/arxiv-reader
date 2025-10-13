import os # for creating a directory and saving files
import time # for a wall clock of the generative model
import argparse # to pass arguments
import urllib.request # to fetch the arxiv paper
from pypdf import PdfReader,PdfWriter # to convert the pdf to plaintext

import numpy as np
from kokoro import KPipeline # to read plaintext
import soundfile as sf # to save the sound data as a wav
# Note: pydub has an implicit dependence on ffmpeg
# ffmpeg is fairly common, especially in places where audio manipuation is used
# if it's not available on the system, falling back on the wav files from the soundfile package is also fine
# switching from wav to flac went from 655MB to 470MB on one example paper, saving almost 30%
from pydub import AudioSegment # to save the sound data as a format other than wav



# Step 0: argument parsing
parser = argparse.ArgumentParser(prog='arxiv-reader',
                                 description='Take an arxiv url or id and read the corresponding paper')
parser.add_argument('paper', type=str, help='The arxiv url or id for a paper to read')
parser.add_argument('-a', '--audio-format', type=str, help='The audio format to export', default='flac')
args = parser.parse_args()
audio_format = args.audio_format
# TODO: validate audio_format up front
# TODO: add option to not use pydub



# Step 1: download the pdf
print(f"Downloading arxiv paper: {args.paper}")
doi = args.paper
filename_pdf = f"{doi}/{doi}.pdf"
if not os.path.exists(doi):
  os.makedirs(doi)

if os.path.isfile(filename_pdf):
  print("Paper file already downloaded, done!")
else:
  urllib.request.urlretrieve(f"https://arxiv.org/pdf/{doi}", filename_pdf)
  print("Download done!")



# Part 2: convert the pdf to text
print("Converting pdf to text")
reader = PdfReader(filename_pdf)
print(f"Found {len(reader.pages)} pages")
filename_txt = f"{doi}/{doi}.txt"
text = ""
for page in reader.pages:
  text = text + page.extract_text().replace("-\n","").replace("\n"," ").replace(". ",".\n")
#print(text)
f = open(filename_txt, "w", encoding="utf-8")
f.write(text)
f.close()
print("Converting done!")



# Part 3: convert text to audio
print("Reading text contents as audio")
voice = "af_heart"
start_time = time.perf_counter()
output_audio = AudioSegment.silent(duration=1)
pipeline = KPipeline(lang_code="a")
generator = pipeline(text, voice=voice)
for i, (gs, ps, audio) in enumerate(generator):
  print(".",end="",flush=True)
  #sf.write(f"{doi}/{voice}_{i:04d}.wav", audio, 24000)
  audio_segment = AudioSegment((audio.numpy() * (2**15-1)).astype(np.int16).tobytes(), frame_rate=24000, sample_width=2, channels=1)
  output_audio += audio_segment
end_time = time.perf_counter()
elapsed_time = end_time - start_time
print()
print(f"Processed {i} audio segments")
print(f"Elapsed generating time: {elapsed_time}")
print("Generating done!")



# Part 4: export audio
print("Exporting audio to {audio_format}")
filename_audio = f"{doi}/{doi}.{audio_format}"
start_time = time.perf_counter()
output_audio.export(filename_audio, format=audio_format)
end_time = time.perf_counter()
elapsed_time = end_time - start_time
print()
print(f"Elapsed exporting time: {elapsed_time}")
print("Exporting audio done!")
