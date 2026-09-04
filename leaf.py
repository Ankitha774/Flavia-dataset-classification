# import libraries

import os
from pathlib import Path
import random
import cv2
import shutil

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pandas as pd

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Conv2D, BatchNormalization,MaxPooling2D,Flatten,Dense,Dropout
from tensorflow.keras.callbacks import ModelCheckpoint,ReduceLROnPlateau
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input
random.seed(42)

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# check gpu
#print("GPUs",tf.config.list_physical_devices("GPU"))

# directories

main_dir = Path.cwd()
print("Image Directory:", main_dir)
output_directory = main_dir/"dataset"
train_dir = output_directory/"train"
val_dir = output_directory/"validation"
test_dir = output_directory/"test"


# create main folders
train_dir.mkdir(parents=True,exist_ok=True)
val_dir.mkdir(parents=True,exist_ok=True)


# display the sample images
labels_df = pd.read_csv("labels.csv",sep="\t")
print(labels_df.head())

labels = labels_df["Common Name(s)"].unique()
print(labels)

for i, label in enumerate(labels):
  print(i ,"--->",label)




# display the sample images
'''
def plot_images(folder_path):
  images = [p for p in folder_path.iterdir()]
  sample = random.sample(images,min(8,len(images)))
  plt.figure(figsize=(16,6))
  for i, image_path in enumerate(sample,start=1):
    plt.subplot(2,4,i)
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    plt.imshow(img)
    plt.title(folder_path.name)
    plt.axis("off")
  plt.tight_layout()
  plt.show()

# display images from image_dir
for label in labels:
   folder_path = main_dir/label
   print("\n visualizing:",label)
   plot_images(folder_path)

'''


for label in labels:
  folder_path = main_dir/label
  images = [p for p in folder_path.iterdir() if p.suffix.lower() in [".jpg",".jpeg",".png"]]
  random.shuffle(images)
  train_split = int(len(images)*0.70)
  val_split = train_split + int(len(images)*0.15)
  train_images = images[:train_split]
  val_images = images[train_split:val_split]
  test_images = images[val_split:]

  train_class_dir = train_dir/label
  val_class_dir = val_dir/label
  test_class_dir = test_dir/label
  
  train_class_dir.mkdir(parents=True,exist_ok=True)
  val_class_dir.mkdir(parents=True,exist_ok=True)
  test_class_dir.mkdir(parents=True,exist_ok=True)

  for image in train_images:
    shutil.copy2(image,train_class_dir/image.name)
   
  for image in val_images:
    shutil.copy2(image,val_class_dir/image.name)

  for image in test_images:
    shutil.copy2(image,test_class_dir/image.name)

  print(f"Done--->{label}")
print(f"Train={len([x for x in train_dir.iterdir()])}")
print(f"Validation={len([x for x in val_dir.iterdir()])}")
print(f"Test = {len([x for x in test_dir.iterdir()])}")

#tf.random.set_seed(42)
np.random.seed(42)
'''
# look into the images 
main_dataset = [train_dir,val_dir,test_dir]
subfolder_length_dictionary = {i:{} for i in main_dataset}
print(subfolder_length_dictionary)
#loop through train val test
for i in main_dataset:
  subfolders = [x for x in i.iterdir() if x.is_dir()]
  print("\nFolder:",i)
  print("number of classes:",len(subfolders))
  for subfolder in subfolders:
    images = [x for x in subfolder.iterdir() if x.suffix.lower() in [".jpg",".jpeg",".png"]]
    subfolder_length_dictionary[i][subfolder.name]=len(images)

print(subfolder_length_dictionary)

# extract the subfolder names and their respective lengths for plotting
subfolder_names = list(subfolder_length_dictionary[train_dir].keys())
print("The subfolder names of train directory:",subfolder_names)

train_lengths = list(subfolder_length_dictionary[train_dir].values())
val_lengths = list(subfolder_length_dictionary[val_dir].values())
test_lengths = list(subfolder_length_dictionary[test_dir].values())

x = np.arange(len(subfolder_names))
width = 0.3

fig,ax = plt.subplots(figsize=(10,6))
rects1 = ax.bar(x-width,train_lengths,width,label='Train')
rects2  = ax.bar(x,test_lengths,width,label='Test')
rects3 = ax.bar(x+width,val_lengths,width,label='validation')
ax.set_ylabel("Number of images")
ax.set_title('Distribution of images in each folder')
ax.set_xticks(x)
ax.set_xticklabels(subfolder_names,rotation=45,ha='right')
ax.legend()
plt.tight_layout()
plt.show()

'''

main_dir = [x for x in main_dir.iterdir() if x.is_dir()]

subfolders = [j for j in train_dir.iterdir() if j.is_dir()]

#create a grid to display the images

#create a grid to display the images
num_cols = 8
num_rows = (len(subfolders)+num_cols-1)//num_cols

fig,axes = plt.subplots(num_rows,num_cols,figsize=(16,num_rows*2.2))
axes = axes.ravel()

for i, subfolder in enumerate(subfolders):
  images = [p for p in subfolder.iterdir()]
  image_path = images[0]
  img= mpimg.imread(image_path)
  axes[i].imshow(img)
  axes[i].axis('off')
  axes[i].set_title(subfolder.name,color='black',fontsize=10)
plt.tight_layout()
plt.show()

# create ImageDataGenerator
batch_size = 32
image_shape=(256,256)

def generate(path):
  if path == train_dir:
   datagen = ImageDataGenerator(rescale=1/255,shear_range=0.2,horizontal_flip=True,vertical_flip=True,brightness_range=[0.5,1.5],rotation_range=40,zoom_range=0.2)
   generator = datagen.flow_from_directory(path,target_size=image_shape,batch_size=batch_size,class_mode='categorical')
  
  elif path in [val_dir,test_dir]:
    datagen = ImageDataGenerator(rescale=1/255)
    generator = datagen.flow_from_directory(path,target_size=image_shape,batch_size=batch_size,class_mode='categorical',shuffle=False)
  return generator

train_generator = generate(train_dir)
validation_generator=generate(val_dir)
test_generator=generate(test_dir)

#####################CREATE A MODEL #################
model = Sequential()

model.add(Input(shape=(256, 256, 3)))

model.add(Conv2D(32, (3,3), activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))
for filter in [64,64,64]:
  model.add(Conv2D(filter,(3,3),activation='relu'))
  model.add(BatchNormalization())
  model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Flatten())
for unit in [512,128]:
  model.add(Dense(unit,activation='relu'))
  if unit == 512:
    model.add(Dropout(0.2))
model.add(Dense(32,activation='softmax'))

# compile the model with adam optimizer, categorical cross entropy loss, accuracy as metrics
model.compile(tf.keras.optimizers.Adam(),loss='categorical_crossentropy',metrics=['accuracy'])

#define model checkpoint - save the best weights during training
checkpoint_callback=ModelCheckpoint("best_epoch_weights.h5",monitor='val_accuracy',save_best_only=True,mode='max',verbose=1)
print(model.summary())

# train the cnn model
epochs=40

lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,      # Wait 3 epochs for validation loss to improve
    min_lr=1e-6,
    verbose=1
)

history = model.fit(train_generator,epochs=epochs,validation_data=validation_generator,callbacks=[checkpoint_callback,lr_scheduler])
best_epoch = np.argmax(history.history['val_accuracy'])+1
print(f"Best epoch is ---> epoch {best_epoch}")

# load the weights of the best model
best_model = model
#compile the best_model with adam optimizer, categorical crossentropy loss, accuracy as metrics
best_model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
best_model.load_weights(r'best_epoch_weights.h5')
#save the entire model
best_model.save("flavia_cnn_model.keras")
#training is complete
print("Training is done and the best model is saved")

#model evaluation on test set
evaluation=best_model.evaluate(test_generator,verbose=0)
print(f"Test Accuracy={round(evaluation[1],2)}")
print(f"Test Loss = {round(evaluation[0],3)}")

# training and validation performance visualization
plt.figure(figsize=(10,6))
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(['Train','Validaton'],loc='upper left')
plt.grid(True)
plt.show()


# generate predictions on test dataset
test_generator.reset()
y_pred = model.predict(test_generator)
y_pred = np.argmax(y_pred,axis=1)
y_true = test_generator.classes

class_labels = list(test_generator.class_indices.keys())
print("classification report:\n")
print(classification_report(y_true,y_pred,target_names=class_labels))
cm = confusion_matrix(y_true,y_pred)
plt.figure(figsize=(12,10))
sns.heatmap(cm,annot=False,fmt='d',cmap='Blues',xticklabels=class_labels,yticklabels=class_labels)
plt.title('Confusion Matrix')
plt.ylabel('True class')
plt.xlabel('Predicted class')
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

