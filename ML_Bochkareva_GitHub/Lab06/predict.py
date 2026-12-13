import argparse
from pathlib import Path
import numpy as np
from tensorflow import keras
from PIL import Image, ImageOps
parser=argparse.ArgumentParser()
parser.add_argument('image')
parser.add_argument('--invert',action='store_true')
args=parser.parse_args()
model=keras.models.load_model(Path(__file__).with_name('fashion.keras'))
im=Image.open(args.image).convert('L').resize((28,28))
if args.invert: im=ImageOps.invert(im)
p=model.predict(np.asarray(im,dtype='float32')[None,...,None]/255,verbose=0)[0]
classes=['Футболка','Брюки','Свитер','Платье','Пальто','Сандалии','Рубашка','Кроссовки','Сумка','Ботинки']
print(classes[int(p.argmax())],float(p.max()))
