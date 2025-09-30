import os # for creating a directory and saving files
import time # for a wall clock of the generative model
import argparse # to pass arguments
import urllib.request # to fetch the arxiv paper
from pypdf import PdfReader # to convert the pdf to plaintext

from kokoro import KPipeline # to read plaintext
import soundfile as sf # to save the sound data as an mp3



# Step 0: argument parsing
parser = argparse.ArgumentParser(prog='arxiv-reader',
                                 description='Take an arxiv url or id and read the corresponding paper')
parser.add_argument('paper', type=str, help='The arxiv url or id for a paper to read')
args = parser.parse_args()



# Step 1: download the pdf
print(f"Downloading arxiv paper: {args.paper}")
doi = args.paper
if not os.path.exists(doi):
  os.makedirs(doi)
else:
  print("Error! A directory corresponding to this paper has already been created.")
  exit(1)
filename_pdf = f"{doi}/{doi}.pdf"
urllib.request.urlretrieve(f"https://arxiv.org/pdf/{doi}", filename_pdf)
print("Download done!")



# Part 2: convert the pdf to text
print("Converting pdf to text")
reader = PdfReader(filename_pdf)
print(f"Found {len(reader.pages)} pages")
text = ""
for page in reader.pages:
  text = text + page.extract_text()
#print(text)
f = open(f"{doi}/{doi}.txt","w")
f.write(text)
f.close()
print("Converting done!")



# Part 3: read the contents
print("Reading text contents as mp3")
voice = "af_heart"
start_time = time.perf_counter()
pipeline = KPipeline(lang_code="a")
generator = pipeline(text, voice=voice)
for i, (gs, ps, audio) in enumerate(generator):
  print(".",end="")
  sf.write(f"{doi}/{voice}_{i:04d}.wav", audio, 24000)
end_time = time.perf_counter()
elapsed_time = end_time - start_time
print()
print("Reading done!")
print(f"Elapsed reading time: {elapsed_time}")
