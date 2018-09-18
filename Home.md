# Spam or Ham
## Introduction 
The dataset for this project was taken from Kaggle.com. This code helps in detecting whether a text is spam or ham. Several operations are performed on the dataset and a bag of words is created (Sparse Matrix). Random forest classifier is used here to classify if a text is spam or ham. With the help of confusion matrix, an accuracy of % is obtained.

## Implementation
### Importing libraries

`import pandas as pd`  
Used for importing dataset

`import re`   
Used for text cleaning

`import nltk`  
Library used for natural language processing

`from nltk.corpus import stopwords`  
Used for importing stop words

`from nltk.stem.porter import PorterStemmer`  
Used for stemming words
  
`from sklearn.feature_extraction.text import CountVectorizer`   
Creates bag of words 

`from sklearn.preprocessing import LabelEncoder`  
Encodes categorical data

`from sklearn.model_selection import train_test_split`  
Used for splitting dataset

`from sklearn.ensemble import RandomForestClassifier`  
Random forest classifier

`from sklearn.metrics import confusion_matrix`  
Used for creating confusion matrix

`from sklearn.model_selection import GridSearchCV`  
Used for performance tuning

### Text cleaning 
`corpus = []`
`for i in range(0,5572):`  
`review = re.sub('[^a-zA-Z]', ' ', dataset['v2'][i])`   
`review = review.lower()`   
`review = review.split()`  
`ps = PorterStemmer()`  
`review = [ps.stem(word) for word in review if not word in set(stopwords.words('english'))]`   
`review = ' '.join(review)`   
`corpus.append(review)`

