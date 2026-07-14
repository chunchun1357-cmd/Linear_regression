#@title Code - Load dependencies

# data
import numpy as np
import pandas as pd

# machine learning
import keras
import ml_edu.experiment
import ml_edu.results

# data visualization
import plotly.express as px

# @title
chicago_taxi_dataset = pd.read_csv("https://download.mlcc.google.com/mledu-datasets/chicago_taxi_train.csv")

#@title Code - Read dataset

# Updates dataframe to use specific columns.
training_df = chicago_taxi_dataset.loc[:, ('TRIP_MILES', 'TRIP_SECONDS', 'FARE', 'COMPANY', 'PAYMENT_TYPE', 'TIP_RATE')]

print('Read dataset completed successfully.')
print('Total number of rows: {0}\n\n'.format(len(training_df.index)))
print(training_df.head(200))

# 머신러닝에서 중요한 건 데이터를 파악하는 것, 데이터셋의 descriptive statistic 확인 하기

#@title Code - View dataset statistics
print('Total number of rows: {0}\n\n'.format(len(training_df.index)))
print(training_df.describe(include='all'))

print("\n각 열의 count를 확인하여 결측치 여부 확인")

answer = '''
What is the maximum fare? 				              Answer: $159.25
What is the mean distance across all trips? 		Answer: 8.2895 miles
How many cab companies are in the dataset? 		  Answer: 31
What is the most frequent payment type? 		    Answer: Credit Card
Are any features missing data? 				          Answer: No
'''

# You should be able to find the answers to the questions about the dataset
# by inspecting the table output after running the DataFrame describe method.
# Run this code cell to verify your answers.

# What is the maximum fare?
max_fare = training_df['FARE'].max()
print("What is the maximum fare? 				Answer: ${fare:.2f}".format(fare = max_fare))

# What is the mean distance across all trips?
mean_distance = training_df['TRIP_MILES'].mean()
print("What is the mean distance across all trips? 		Answer: {mean:.4f} miles".format(mean = mean_distance))

# How many cab companies are in the dataset?
num_unique_companies =  training_df['COMPANY'].nunique()
print("How many cab companies are in the dataset? 		Answer: {number}".format(number = num_unique_companies))

# What is the most frequent payment type?
most_freq_payment_type = training_df['PAYMENT_TYPE'].value_counts().idxmax()
print("What is the most frequent payment type? 		Answer: {type}".format(type = most_freq_payment_type))

# Are any features missing data?
missing_values = training_df.isnull().sum().sum()
print("Are any features missing data? 				Answer:", "No" if missing_values == 0 else "Yes")

# ML 시 중요한 것은 어떤 Feature가 label과 관련있는 지 판단하는 것
# correlation matrix, 상관관계 행렬을 이용해서 어떤 feature 값들이 label과 잘 관련되어 있는지 확인

#@title Code - View correlation matrix
print(training_df.corr(numeric_only = True))

#@title Double-click to view answers about the correlation matrix

# Which feature correlates most strongly to the label FARE?
# ---------------------------------------------------------
answer = '''
The feature with the strongest correlation to the FARE is TRIP_MILES.
As you might expect, TRIP_MILES looks like a good feature to start with to train
the model. Also, notice that the feature TRIP_SECONDS has a strong correlation
with fare too.
'''
print(answer)


# Which feature correlates least strongly to the label FARE?
# -----------------------------------------------------------
answer = '''The feature with the weakest correlation to the FARE is TIP_RATE.'''
print(answer)

# pair plot으로 feature들 사이의 관계를 확인
#@title Code - View pairplot
print("\n=== Pair plot ===")
fig = px.scatter_matrix(training_df, dimensions=["FARE", "TRIP_MILES", "TRIP_SECONDS"])
fig.write_html("pair_plot.html")

print("pair_plot.html 파일로 저장 완료")
# explorer.exe . (현재 폴더 열기)로 pair_plot 확인

# Define ML functions = 함수를 정의. 어떤 작업을 반복해서 사용할 수 있도록 코드 묶음을 만든다.
# 모델학습에 사용할 함수들을 미리 만들어 두는 단계

#@title Code - Define ML functions

def create_model(
    settings: ml_edu.experiment.ExperimentSettings,
    metrics: list[keras.metrics.Metric],
) -> keras.Model:
  """Create and compile a simple linear regression model."""
  # Describe the topography of the model.
  # The topography of a simple linear regression model
  # is a single node in a single layer.
  inputs = {name: keras.Input(shape=(1,), name=name) for name in settings.input_features}
  concatenated_inputs = keras.layers.Concatenate()(list(inputs.values()))
  outputs = keras.layers.Dense(units=1)(concatenated_inputs)
  model = keras.Model(inputs=inputs, outputs=outputs)

  # Compile the model topography into code that Keras can efficiently
  # execute. Configure training to minimize the model's mean squared error.
  model.compile(optimizer=keras.optimizers.RMSprop(learning_rate=settings.learning_rate),
                loss="mean_squared_error",
                metrics=metrics)

  return model


def train_model(
    experiment_name: str,
    model: keras.Model,
    dataset: pd.DataFrame,
    label_name: str,
    settings: ml_edu.experiment.ExperimentSettings,
) -> ml_edu.experiment.Experiment:
  """Train the model by feeding it data."""

  # Feed the model the feature and the label.
  # The model will train for the specified number of epochs.
  features = {name: dataset[name].values for name in settings.input_features}
  label = dataset[label_name].values
  history = model.fit(x=features,
                      y=label,
                      batch_size=settings.batch_size,
                      epochs=settings.number_epochs)

  return ml_edu.experiment.Experiment(
      name=experiment_name,
      settings=settings,
      model=model,
      epochs=history.epoch,
      metrics_history=pd.DataFrame(history.history),
  )

print("SUCCESS: defining linear regression functions complete.")

# 하나의 feature로 택시요금 FARE를 예측하는 모델을 학습
# 상관관계 행렬에서 가장 FARE와 상관되었던 TRIP_MILES를 Feature로 사용

#@title Code - Experiment 1

# The following variables are the hyperparameters.
settings_1 = ml_edu.experiment.ExperimentSettings(
    learning_rate = 0.001,
    number_epochs = 20,
    batch_size = 50,
    input_features = ['TRIP_MILES']
)

metrics = [keras.metrics.RootMeanSquaredError(name='rmse')]

# 모델이 만들어짐
model_1 = create_model(settings_1, metrics)

# 학습함
experiment_1 = train_model('one_feature', model_1, training_df, 'FARE', settings_1)

# ml_edu.results의 두 함수는 fig 객체를 반환하지 않으므로(내부에서 그리고 끝냄),
# 로직을 다시 짜지 않고 결과물만 가로채서 html로 저장하는 헬퍼를 만들어 재사용한다.

import base64
import io
import matplotlib.pyplot as plt
import plotly.graph_objects as go


def save_experiment_metrics_html(experiment, metrics, out_path):
  """plot_experiment_metrics(matplotlib)이 그린 그림을 캡처해 html로 저장."""
  ml_edu.results.plot_experiment_metrics(experiment, metrics)
  buf = io.BytesIO()
  plt.gcf().savefig(buf, format="png")
  plt.close(plt.gcf())
  encoded = base64.b64encode(buf.getvalue()).decode("ascii")
  with open(out_path, "w") as f:
    f.write(f'<html><body><img src="data:image/png;base64,{encoded}"></body></html>')


def save_model_predictions_html(experiment, dataset, label_name, out_path):
  """plot_model_predictions(plotly)의 fig.show() 호출을 가로채 fig를 html로 저장."""
  original_show = go.Figure.show
  captured = {}
  go.Figure.show = lambda self, *a, **k: captured.setdefault("fig", self)
  ml_edu.results.plot_model_predictions(experiment, dataset, label_name)
  go.Figure.show = original_show
  captured["fig"].write_html(out_path, auto_open=False)


save_experiment_metrics_html(experiment_1, ['rmse'], "experiment_1_rmse.html")
save_model_predictions_html(experiment_1, training_df, 'FARE', "experiment_1_predictions.html")

print("Saved experiment plots.")

#@title Double-click to view answers for training model with one feature

# How many epochs did it take to converge on the final model?
# -----------------------------------------------------------------------------
answer = """
Use the loss curve to see where the loss begins to level off during training.

With this set of hyperparameters:

  learning_rate = 0.001
  epochs = 20
  batch_size = 50

it takes about 5 epochs for the training run to converge to the final model.
"""
print(answer)

# How well does the model fit the sample data?
# -----------------------------------------------------------------------------
answer = '''
It appears from the model plot that the model fits the sample data fairly well.
'''
print(answer)

#@title Code - Experiment 2

# The following variables are the hyperparameters.
# TODO - Adjust these hyperparameters to see how they impact a training run.
settings_2 = ml_edu.experiment.ExperimentSettings(
    learning_rate = 0.001,
    number_epochs = 20,
    batch_size = 50,
    input_features = ['TRIP_MILES']
)

metrics = [keras.metrics.RootMeanSquaredError(name='rmse')]

model_2 = create_model(settings_2, metrics)

experiment_2 = train_model('one_feature_hyper', model_2, training_df, 'FARE', settings_2)

save_experiment_metrics_html(experiment_2, ['rmse'], "experiment_2_rmse.html")
save_model_predictions_html(experiment_2, training_df, 'FARE', "experiment_2_predictions.html")

print("Saved experiment 2 plots.")

#@title Double-click to view answers for hyperparameter experiments

# How did raising the learning rate impact your ability to train the model?
# -----------------------------------------------------------------------------
answer = """
When the learning rate is too high, the loss curve bounces around and does not
appear to be moving towards convergence with each iteration. Also, notice that
the predicted model does not fit the data very well. With a learning rate that
is too high, it is unlikely that you will be able to train a model with good
results.
"""
print(answer)

# How did lowering the learning rate impact your ability to train the model?
# -----------------------------------------------------------------------------
answer = '''
When the learning rate is too small, it may take longer for the loss curve to
converge. With a small learning rate the loss curve decreases slowly, but does
not show a dramatic drop or leveling off. With a small learning rate you could
increase the number of epochs so that your model will eventually converge, but
it will take longer.
'''
print(answer)

# Did changing the batch size effect your training results?
# -----------------------------------------------------------------------------
answer = '''
Increasing the batch size makes each epoch run faster, but as with the smaller
learning rate, the model does not converge with just 20 epochs. If you have
time, try increasing the number of epochs and eventually you should see the
model converge.
'''
print(answer)