# Seq2Seq

## 번역

**기계 번역**은 한 언어로 된 입력 문장을 다른 언어의 문장으로 변환하는 작업이다.

### 번역 전에 원문 전체를 읽는 이유

RNN은 토큰을 순서대로 읽으며 지금까지 읽은 정보를 Hidden State에 담는다. 다음 세 문장은 모두 `나는 사과를`로 시작하지만 마지막 동사에 따라 영어 번역이 달라진다.

| 한국어 원문            | 영어 번역                 |
| ---------------------- | ------------------------- |
| 나는 사과를 **먹었다** | I **ate** an apple        |
| 나는 사과를 **샀다**   | I **bought** an apple     |
| 나는 사과를 **버렸다** | I **threw** an apple away |

`나는 사과를`까지만 읽은 시점에는 학습 데이터에서 자주 등장한 동사를 추측할 수 있지만, 이 세 문장을 구분할 정보는 아직 없다. 반면 영어에서는 동사가 `I` 바로 뒤에 온다. RNN 기반 Seq2Seq는 이처럼 원문의
뒤쪽 정보가 번역문의 앞부분에 필요할 수 있으므로, 원문 전체를 읽은 뒤 번역을 시작한다.

### RNN 기반 Seq2Seq의 구조

**Seq2Seq(Sequence-to-Sequence)**는 입력 시퀀스를 받아 출력 시퀀스를 생성하는 모델이다. 기본 RNN 기반 Seq2Seq의 번역 과정은 다음과 같다.

1. **인코더(Encoder)**는 입력 데이터를 모델이 활용할 수 있는 표현으로 변환하고 전달한다
2. **문맥 벡터(Context Vector)**는 인코더가 읽은 원문의 정보를 담아 디코더에 전달한다
3. **디코더(Decoder)**는 전달받은 원문 정보와 지금까지 만든 번역을 참고해 출력한다

## 문맥 벡터(Context Vector)를 전달하는 방법

인코더의 마지막 Hidden State를 디코더의 초기 Hidden State로 한 번만 전달할 경우, 디코더가 단어를 순차적으로 생성하면서 원문의 문맥 정보가 점차 소실될 수 있다.

이를 완화하기 위해 문맥 벡터 `c`를 디코더의 RNN 셀과 출력층에 매 시점마다 직접 전달하는 방식을 사용한다.

### 1. RNN 셀에 문맥 벡터 전달

현재 입력 토큰의 임베딩 벡터와 문맥 벡터를 이어 붙인(Concatenate) 후, 이전 Hidden State와 함께 RNN 셀에 입력한다.

$$
s_t = f(s_{t-1}, [E(y_{t-1});c])
$$

- `s_t-1`: 디코더의 이전 Hidden State
- `s_t`: 현재 시점의 Hidden State
- `E(y_t-1)`: 현재 입력 토큰의 임베딩 벡터
- `c`: 인코더에서 전달한 문맥 벡터
- `f`: RNN 셀
- `[ ; ]`: 벡터를 이어 붙이는 연산

### 2. 출력층에 문맥 벡터 전달

기존 RNN 언어 모델에서는 Hidden State만 출력층에 전달했지만, 이 구조에서는 현재 Hidden State, 입력 토큰의 임베딩 벡터, 문맥 벡터를 함께 전달한다.

$$
P_\theta(y_t \mid y_1,\ldots,y_{t-1},c)
= [g(s_t,E(y_{t-1}),c)]_{y_t}
$$

세 벡터를 이어 붙인 뒤 Linear Layer와 Softmax를 통해 다음 토큰의 확률 분포를 계산한다.

### 3. 예측 과정

`t=2`인 시점을 예로 들면,

1. `I`의 임베딩 벡터와 문맥 벡터 `c`, 이전 Hidden State를 이용해 `s2`를 계산한다.
2. `s2`, `I`의 임베딩 벡터, 문맥 벡터 `c`를 출력층에 전달한다.
3. Softmax를 통해 `ate`를 비롯한 다음 토큰의 확률을 계산한다.

즉, 동일한 문맥 벡터가 한 시점에서 두 번 사용된다.

### 한계

문맥 벡터를 매 시점마다 전달하여 디코더에서 발생하는 정보 소실 문제를 완화할 수 있다.

하지만 여전히 인코더의 전체 문맥 정보를 하나의 고정된 크기의 벡터에 압축해야 한다는 한계가 존재한다.

> Attention은 이러한 한계를 완화하기 위해 인코더의 모든 Hidden State를 참고하고, 각 예측 시점마다 중요도에 따라 새로운 문맥 벡터를 생성한다.

## LSTM 기반 Seq2Seq 구현

### 1. Encoder

입력 데이터를 임베딩 벡터로 변환한 후 LSTM을 통해 각 시점의 Hidden State를 계산한다.

```python
class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True)

    def forward(self, src):
        outputs, (h, c) = self.lstm(self.embedding(src))
        return outputs, (h[0], c[0])
```

**LSTM의 반환값**

| 반환값    | 설명                                      |
| --------- | ----------------------------------------- |
| `outputs` | 마지막 LSTM 층의 모든 시점의 Hidden State |
| `h`       | 마지막 시점의 Hidden State                |
| `c`       | 마지막 시점의 Cell State                  |

**실행 결과**

```text
입력 : (2, 5)
outputs : (2, 5, 64)
h : (2, 64)
outputs의 마지막 단계가 h와 같은가 : True
```

`outputs[:, -1]`은 마지막 시점의 Hidden State인 `h`와 동일하다. 이 벡터를 문맥 벡터(Context Vector)로 사용한다.

### 입력 길이에 따른 문맥 벡터의 크기

| 입력 길이 | outputs      | Context Vector |
| --------- | ------------ | -------------- |
| 3         | (2, 3, 64)   | (2, 64)        |
| 20        | (2, 20, 64)  | (2, 64)        |
| 100       | (2, 100, 64) | (2, 64)        |

입력 시퀀스가 길어지면 `outputs`의 크기는 증가하지만, 문맥 벡터의 크기는 일정하게 유지된다.

따라서 Decoder는 입력 길이에 관계없이 동일한 크기의 문맥 벡터를 받는다. 하지만 모든 문맥 정보를 하나의 벡터에 압축하기 때문에 정보 소실이 발생할 수 있다.

---

### 2. Decoder

Encoder는 전체 입력 시퀀스를 알고 있기 때문에 `nn.LSTM`을 사용하지만, Decoder에서는 현재 시점의 예측 결과를 다음 시점의 입력으로 사용해야 하므로 한 시점씩 연산하는 `nn.LSTMCell`을 사용한다.

| 구분          | 설명                        |
| ------------- | --------------------------- |
| `nn.LSTM`     | 전체 시퀀스를 전달받아 처리 |
| `nn.LSTMCell` | 한 시점의 연산을 수행       |

#### 문맥 벡터 생성

```python
def make_context(self, state, enc_outputs, t):
    return enc_outputs[:, -1]
```

Encoder의 마지막 Hidden State를 문맥 벡터로 사용한다.

#### Decoder의 연산 과정

```python
def forward(self, prev_token, state, enc_outputs, t):
    y = self.embedding(prev_token)
    context = self.make_context(state, enc_outputs, t)
    h, c = self.cell(torch.cat([y, context], dim=-1), state)
    logits = self.fc_out(torch.cat([h, y, context], dim=-1))
    return logits, (h, c)
```

문맥 벡터는 한 시점에서 두 번 사용된다.

- **입력 쪽:** 입력 토큰의 임베딩 벡터와 문맥 벡터를 이어 붙이고, 이전 상태와 함께 LSTMCell에 전달하여 새로운 Hidden State를 계산한다.
- **출력 쪽:** 새로운 Hidden State, 임베딩 벡터, 문맥 벡터를 이어 붙여 출력층에서 다음 토큰의 점수를 계산한다.

**벡터의 크기 변화**

| 구분                   | Shape    |
| ---------------------- | -------- |
| 임베딩 벡터(y)         | (2, 32)  |
| 문맥 벡터(context)     | (2, 64)  |
| LSTMCell 입력          | (2, 96)  |
| 새로운 Hidden State(h) | (2, 64)  |
| 출력층 입력            | (2, 160) |
| 최종 출력(Logits)      | (2, 13)  |

※ `context`는 문맥 벡터이며, `c`는 LSTM의 Cell State이다.

### Logits와 Softmax

Logits는 Softmax를 적용하기 전의 예측 점수이다.

`cross_entropy()`는 내부적으로 LogSoftmax에 해당하는 연산을 수행하기 때문에 Softmax를 미리 적용하지 않고 Logits를 그대로 전달한다.

---

### 3. Teacher Forcing

모델을 학습할 때 이전 시점의 예측값이 아닌 실제 정답을 다음 시점의 입력으로 사용하는 방법이다.

예를 들어 다음과 같은 수열이 있다고 가정한다.

- 입력 : 3 1 4
- 정답 : 4 1 3
- 모델의 예측 : 4 7 ...

두 번째 숫자를 `1`이 아닌 `7`로 잘못 예측했을 때,

| 구분                   | 다음 시점의 입력 |
| ---------------------- | ---------------- |
| 학습 (Teacher Forcing) | 실제 정답인 1    |
| 생성 (Inference)       | 모델이 예측한 7  |

Teacher Forcing을 사용하면 이전 예측이 틀리더라도 올바른 문맥을 기반으로 다음 토큰을 예측하도록 학습할 수 있다.

잘못된 예측에 대한 손실은 그대로 계산한다.

### 4. Exposure Bias (노출 편향)

학습할 때는 실제 정답을 입력받지만, 생성할 때는 모델이 직접 예측한 값을 입력받는다.

이처럼 학습 과정과 실제 생성 과정에서 입력 데이터의 분포가 달라지는 문제를 Exposure Bias라고 한다.

실제 생성 과정에서는 이전 시점의 잘못된 예측이 다음 시점의 예측에도 영향을 줄 수 있다.

따라서 학습 손실이 낮더라도 실제 생성 결과가 정확한지 별도로 확인해야 한다.

### LSTM 기반 Seq2Seq의 한계

LSTM을 사용하여 기울기 소실과 장기 의존성 문제를 완화할 수 있다.

하지만 입력 시퀀스의 길이가 증가하더라도 Hidden State, Cell State, Context Vector의 크기는 일정하게 유지된다.

따라서 전체 문맥 정보를 고정된 크기의 벡터에 압축하는 과정에서 정보 소실이 발생할 수 있다. 이를 **정보 병목 현상(Information Bottleneck)**이라고 한다.

이러한 한계를 완화하기 위해 마지막 Hidden State에만 의존하지 않고, 모든 Encoder Hidden State의 중요도를 계산하여 활용하는 **Attention**이 도입되었다.

---

### 5. Seq2Seq의 학습과 생성

#### 학습 (forward)

```python
for t in range(tgt_in.size(1)):
    out, state = self.decoder(tgt_in[:, t], state, enc_outputs, t)
    logits.append(out)
```

`tgt_in[:, t]`를 통해 실제 정답 토큰을 Decoder의 입력으로 전달한다.

즉, Teacher Forcing을 적용한 방식이다.

#### 생성 (generate)

```python
for t in range(max_len):
    out, state = self.decoder(token, state, enc_outputs, t)
    token = out.argmax(dim=-1)
    result.append(token)
```

모델이 예측한 토큰 중 가장 높은 점수를 가진 토큰을 다음 시점의 입력으로 사용한다.

이처럼 매 시점에서 가장 높은 점수를 가진 토큰을 선택하는 방법을 **Greedy Decoding(탐욕적 디코딩)**이라고 한다.

---

### 6. 입력과 정답 데이터 구성

Decoder가 현재 토큰을 입력받아 다음 토큰을 예측할 수 있도록 입력과 정답을 한 자리씩 어긋나게 구성한다.

```python
src, tgt = make_batch(1, 3)

tgt_in = tgt[:, :-1] # 마지막 EOS 제외
tgt_out = tgt[:, 1:] # 처음 BOS 제외
```

**실행 결과**

```text
입력 수열 : [9, 8, 8]
전체 정답 : [1, 8, 8, 9, 2]
```

| Decoder 입력 | 예측해야 할 정답 |
| ------------ | ---------------- |
| 1 (BOS)      | 8                |
| 8            | 8                |
| 8            | 9                |
| 9            | 2 (EOS)          |

- BOS : 시퀀스의 시작을 나타내는 토큰
- EOS : 시퀀스의 끝을 나타내는 토큰

## 주요 용어 정리

| 용어            | 설명                                                |
| --------------- | --------------------------------------------------- |
| Encoder         | 입력 시퀀스의 문맥 정보를 처리                      |
| Decoder         | 문맥 정보를 기반으로 새로운 시퀀스를 생성           |
| Context Vector  | 입력 시퀀스의 문맥 정보를 표현한 벡터               |
| LSTMCell        | 한 시점의 LSTM 연산을 수행                          |
| Concatenate     | 여러 벡터를 하나의 벡터로 이어 붙이는 연산          |
| Logits          | Softmax 적용 전의 예측 점수                         |
| Teacher Forcing | 학습 시 이전 시점의 정답을 다음 입력으로 사용       |
| Exposure Bias   | 학습과 실제 생성 과정에서 발생하는 입력 분포의 차이 |
| Greedy Decoding | 매 시점에서 가장 높은 점수의 토큰을 선택            |
