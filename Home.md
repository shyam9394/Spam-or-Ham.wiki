# Spam or Ham
## Introduction 
The dataset for this project was taken from Kaggle.com. This code helps in detecting whether a text is spam or ham. Several operations are performed on the dataset and a bag of words is created (Sparse Matrix). Random forest classifier is used here to classify if a text is spam or ham. With the help of confusion matrix, an accuracy of 97.8% is obtained.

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

### Importing dataset  
`dataset = pd.read_csv('spam.csv', sep=',', engine='python')`

![](https://lh3.googleusercontent.com/AwClWINb6fBGgY4hRBnVucpm4M2ghhWr-jx36WHX174e4OInOOeQXo3yEq70ab8o-hz7RMbJIX2hcr0LwjnFkTWzj3V9596k42ONR23LTmd6bPWgH89hR_iqnCQG8ZgBUD6Net3WM06L2QV58okWkeAdSI7F-r8W7potXE0XmdANR2M-Blrm0oZ3sWcax40eEYzL6JK8i_Z3RMb1duf2JNUo4vaivZhTmdKkIdTvZOc5Od2v_6djobSBgbDfLSXQbCcdY7_6h-70TT-qocE-_T1fx1_PZcA7bmTitIY8W8WLdcNLIQPz6FxgmbT9Fs0sRLKKLe48iaj1NGDlHBx7jg7SzsgOoy4HCwpcgy0jr2LDAFnwr_x0Ey93KyzgCwzH5DQGAG8Cjt9EV9uWlfBSq8cln-_WASJ6Lrkr3BowQon3yy8cW1g8DCd-J2udxTeXxWFPGBl_1SYogOzAW7AJyU5_BIa6qJ51-eGefJqsSxUO132mJjioisTFKsoF6-kRLWk4DBQIQ6pUIei4vyjSI9lH727yNY2elUznUfwidXpOh9jm3sVz-fOL0MjzxgDHTna29ew6LeLkKzuKdtbiVbQMNcu43gheNpHptUrFI8RzfbWqGSNciTKw0A-QCj0=w614-h540-no)

The dataset contains 5 columns v1, v2, unnamed:2, unnamed:3, unnamed:4. Only the columns v1 and v2 are used, where v1 is the dependent variable and v2 is the independent variable.

### Text cleaning 
`corpus = []`

![](https://lh3.googleusercontent.com/ukBEEl7z3MeyVd0rSV8PFY2lgoXTc7UnmiZLaN09je2WHlIB-NOL40_4A3NI_3SeSNxjWCarOQX1JW7ZUgXvZpw-uPRBDlCEwdSNMJpzSdZZ4tHUMYH64mN5nCO27aRW_aL5_ygjgg8mcp0JEXAEg_TxzR0XTj4ttf85zDNASWd8YyOH6XmFKji60DIpeqsbtjUeFJ6-acBP-tZfpUBlJ1d8VbDZpcmMpPvhUDwGj70jNexYjXCSz6VVRe8mEestaa2QqICmncVFf_kLxLBJswqGFliSwCdcGlwKCy6yS92IWEkv0cpLn63b20z680ETWKp_h4WXo8y6WPnOkLpfZNrduiN5ucWunjVej_2Qa6U2jbN8u6z4ZJR1eUfmnjesD5Xx58TI7g5LXqfd-8IDCuT1_x0GI-IaUmmdDTpwLRxYPC6ickV4taqYk8MRjnHHDZH-deMMHVjKoV9kRaTAaQFw2PiNMc50-ve0k7pB1zK56n6jcFLgxLu7aI1aYAd8OR1YhY7x0Zxm6-_Hv6JawEeBSg11pbQZAMV1X3jwa0PspjGZb9R9BWlgD04pVO9wCn6U4E65kiDDU7qZaFwxKHqyWLdviPAmoPpEppYsbiH7Jbk2saaGteH3BVKbFOQ=w514-h180-no)

A corpus is created which is a list that is initially empty. After performing text cleaning, the corpus contains a huge list of text without anything unnecessary.

`for i in range(0,5572):`  

Several operations are performed on text dataset. A for loop is applied, hence these operations are applied on the entire list



`review = re.sub('[^a-zA-Z]', ' ', dataset['v2'][i])` 

  
`review = review.lower()`   
`review = review.split()`  
`ps = PorterStemmer()`  
`review = [ps.stem(word) for word in review if not word in set(stopwords.words('english'))]`   
`review = ' '.join(review)`   
`corpus.append(review)`

### Creating a bag of words  
`cv=CountVectorizer(max_features = 2500)`  
`X=cv.fit_transform(corpus).toarray()`  
`y=dataset.iloc[:,0].values`

### Encoding Categorical data  
`labelencoder=LabelEncoder()`  
`y=labelencoder.fit_transform(y)`

### Splitting dataset into training and test set
`X_train,X_test,y_train,y_test=train_test_split(X,y,test_size = 0.2, random_state =0)`

### Applying Random forest classifier  
`classifier = RandomForestClassifier(n_estimators = 100, criterion = 'entropy', random_state = 0, n_jobs = -1)` 
`classifier.fit(X_train, y_train)`

### Predicting the test set results  
`y_pred = classifier.predict(X_test)`

### confusion matrix  
`cm = confusion_matrix(y_pred,y_test)`

### Parameter tuning  
`grid_search = GridSearchCV(estimator = classifier,`  
                           `param_grid = parameters,`  
                           `scoring = 'accuracy',`  
                           `cv = 10,`  
                           `n_jobs = -1)`  
`grid_search = grid_search.fit(X_train, y_train)`  
`best_accuracy = grid_search.best_score_`  
`best_parameters = grid_search.best_params_`

