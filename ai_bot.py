#ДЛЯ УСТАНОВКИ В ТЕРМИНАЛ
#pip install pyTelegramBotAPI
#pip install numpy
#pip install keras
#pip install requests
#pip install tensorflow
#pip install Pillow
#wget https://github.com/OlafenwaMoses/ImageAI/releases/download/3.0.0-pretrained/yolov3.pt
#pip install imageai --upgrade
#pip install filetype
#pip install rembg
#pip install onnxruntime
#pip install wordcloud
#pip install pymorphy3

import telebot
import numpy
import keras
import requests
import tensorflow
from imageai.Classification import ImageClassification
from imageai.Detection import ObjectDetection
from imageai.Detection import VideoObjectDetection
from imageai.Classification.Custom import ClassificationModelTrainer
from imageai.Detection.Custom import DetectionModelTrainer
from google.colab import files
import filetype
import random
from google.colab.patches import cv2_imshow
import cv2
from rembg import remove
import numpy as np
import pymorphy3
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.probability import FreqDist
from wordcloud import WordCloud
from matplotlib import pyplot as plt
import inspect
from PIL.Image import new
from telebot import types
import os

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

bot_token = "ВАШ ТОКЕН"
bot = telebot.TeleBot(bot_token)

def getargspec(func):
    """Совместимость с inspect.getargspec через getfullargspec"""
    from collections import namedtuple
    FullArgSpec = inspect.getfullargspec(func)
    ArgSpec = namedtuple('ArgSpec', 'args varargs keywords defaults')
    return ArgSpec(FullArgSpec.args, FullArgSpec.varargs, FullArgSpec.varkw, FullArgSpec.defaults)

inspect.getargspec = getargspec

def summarization(text, count):
  sentences = sent_tokenize(text, language='russian')
  stop_words = set(stopwords.words('russian'))
  words = word_tokenize(text)
  words = [word.lower() for word in words if word.isalpha()]
  words = [word for word in words if word not in stop_words]
  morph = pymorphy3.MorphAnalyzer()
  words = [morph.parse(word)[0].normal_form for word in words]
  freq_dist = FreqDist(words)
  sentence_scores = {}
  for i, sentence in enumerate(sentences):
    sentence_words = word_tokenize(sentence.lower())
    morph = pymorphy3.MorphAnalyzer()
    sentence_words = [morph.parse(word)[0].normal_form for word in sentence_words]
    sentence_score = sum([freq_dist[word] for word in sentence_words if word in freq_dist])
    sentence_scores[i] = sentence_score
  sorted_scores = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)
  selected_sentences = sorted_scores[:count]
  selected_sentences = sorted(selected_sentences)
  summary = ' '.join([sentences[i] for i, _ in selected_sentences])
  return summary

def change_back(background, img):
   path = img.file_path.split('/')[-1]
   with open(path, 'rb') as i:
    input = i.read()
   output = remove(input)
   nparr = np.frombuffer(output, np.uint8)
   o = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
   x, y = 0, 0
   background = cv2.resize(background, (o.shape[1], o.shape[0]), interpolation = cv2.INTER_AREA)
   res = np.copy(background)
   place = res[y: y + o.shape[0], x: x + o.shape[1]]
   a = o[..., 3:].repeat(3, axis=2).astype('uint16')
   place[...] = (place.astype('uint16') * (255 - a) // 255) + o[..., :3].astype('uint16') * a // 255
   return res

def detect_objects(image):
  k = ["+","-","/","*","!","&","$","#","?","@","a","b","c","d","e","f","g","h","i","j","k","l","n","o","p","q","r","s","t","u","v","w","x","y","z","A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z","1","2","3","4","5","6","7","8","9","0"]
  h=""
  for i in range(8):
    h+=random.choice(k)
  detector = ObjectDetection()
  model_path = "yolov3.pt"
  detector.setModelTypeAsYOLOv3()
  detector.setModelPath(model_path)
  detector.loadModel()
  output = f"output_image_{h}.jpg"
  detections = detector.detectObjectsFromImage(
    input_image=f"{image}",
    output_image_path=output,
    minimum_percentage_probability=30)
  return detections, output

def analyze_objects(detection, spisok):
  for eachObject in detection:
    b = (eachObject["name"])
    spisok.append(b)
  return spisok

@bot.message_handler(commands=['start'])
def start(message):
  bot.send_message(
      message.chat.id,
      text='''Это новейший телеграмм бот с искусственным интеллектом!\nЧтобы увидеть все команды, отправьте команду /commands'''
  )

@bot.message_handler(commands=['commands'])
def commands(message):
  bot.send_message(
      message.chat.id,
      text='''Вот все команды:\n/sort - сокращает текст\n/change_back - меняет фон картинки\n/face - фейс-контроль для кошек и людей :)'''
  )

@bot.message_handler(commands=['sort'])
def sort(message):
  msg = bot.send_message(message.chat.id, "Отправьте мне текст, который нужно сократить:")

  bot.register_next_step_handler(msg, process_text_step)
def process_text_step(message):
  if not message.text:
      bot.send_message(message.chat.id, "Ошибка! Пожалуйста, отправьте текстовое сообщение.")
      return
  user_text = message.text
  msg = bot.send_message(message.chat.id, "До скольки предложений его сократить?(Введите число):")
  bot.register_next_step_handler(msg, get_count_step, user_text)

def get_count_step(message, user_text):
  if not message.text or not message.text.isdigit():
      bot.send_message(message.chat.id, "Ошибка! Пожалуйста, введите корректное число.")
      return
  count_str = str(message.text)
  count = int(count_str)
  short_text = summarization(user_text, count)
  bot.send_message(message.chat.id, text=f"{short_text}")



@bot.message_handler(commands=['change_back'])
def ask_photo(message: types.Message):
  msg = bot.send_message(message.chat.id, "Пришлите мне фотографию, на которой нужно заменить фон.")
  bot.register_next_step_handler(msg, get_photo)
def get_photo(message: types.Message):
  if not message.photo:
    msg = bot.send_message(message.chat.id, "Ошибка! Пожалуйста, отправьте именно картинку (как фото).")
    bot.register_next_step_handler(msg, get_photo)
    return
  photo = message.photo
  file_info = bot.get_file(photo[-1].file_id)
  msg = bot.send_message(message.chat.id, "Теперь пришлите фон, который нужно подставить.")
  bot.register_next_step_handler(msg, get_background, file_info)
def get_background(message: types.Message, main_file_info):
  if not message.photo:
    msg = bot.send_message(message.chat.id, "Ошибка! Отправьте картинку для фона:")
    bot.register_next_step_handler(msg, get_background, main_file_info)
    return
  bg_photo = message.photo
  bg_file_info = bot.get_file(bg_photo[-1].file_id)

  main_filename = main_file_info.file_path.split('/')[-1]
  bg_filename = bg_file_info.file_path.split('/')[-1]
  downloaded_main = bot.download_file(main_file_info.file_path)
  with open(main_filename, 'wb') as f:
    f.write(downloaded_main)
  downloaded_bg = bot.download_file(bg_file_info.file_path)
  with open(bg_filename, 'wb') as k:
    k.write(downloaded_bg)
  background_image = cv2.imread(bg_filename)
  result = change_back(background_image, main_file_info)
  success, encoded_image = cv2.imencode('.png', result)
  if success:
    bot.send_photo(message.chat.id, encoded_image.tobytes())
  else:
    bot.send_message(message.chat.id, "Произошла ошибка.")
  if os.path.exists(main_filename):
    os.remove(main_filename)
  if os.path.exists(bg_filename):
    os.remove(bg_filename)


@bot.message_handler(commands=['face'])
def ask_photo(message: types.Message):
  msg = bot.send_message(message.chat.id, "Пришлите мне фотографию для распознавания.")
  bot.register_next_step_handler(msg, get_photo)
def get_photo(message: types.Message):
  if not message.photo:
    msg = bot.send_message(message.chat.id, "Ошибка! Пожалуйста, отправьте именно картинку (как фото).")
    bot.register_next_step_handler(msg, get_photo)
    return
  photo = message.photo
  file_info = bot.get_file(photo[-1].file_id)
  file_name = file_info.file_path.split('/')[-1]
  downloaded_file = bot.download_file(file_info.file_path)
  with open(file_name, 'wb') as new_file:
    new_file.write(downloaded_file)
  d, outr = detect_objects(file_name)
  s = []
  c = analyze_objects(d,s)
  if 'person' in c and 'cat' in c:
    bot.send_message(
        message.chat.id,
        text='Кощечке и человеку доступ вдвойне разрешен!'
    )
  elif 'person' in c:
    bot.send_message(
        message.chat.id,
        text='Людям доступ разрешен.'
    )
  elif 'cat' in c:
    bot.send_message(
        message.chat.id,
        text='Мяу! Котикам вход без очереди!'
    )
  elif 'dog' in c:
    bot.send_message(
        message.chat.id,
        text='Хоть и собачек я не упоминал, но вам тоже можно, гав!'
    )
  else:
    bot.send_message(
        message.chat.id,
        text='Вход только для людей и котиков. Остальные не допускаются!'
    )
  if os.path.exists(file_name):
            os.remove(file_name)
  if outr and os.path.exists(outr):
            os.remove(outr)
bot.polling()
