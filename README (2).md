# Industrial Safety Monitoring with YOLO

Sistema de visão computacional para detecção automática de não conformidades operacionais, como uso incorreto de EPIs e utilização de celular em ambiente industrial.

Projeto focado em automação de segurança, redução de riscos e monitoramento em tempo real.

---

## Arquitetura do Sistema

```
Câmera → YOLOv8 → Associação EPI/Pessoa (IoU)
       → Infração detectada?
           ├── Sim → Salva imagem em dataset/infractions/
           │       → Registra no CSV em logs/
           │       → Envia e-mail ao gestor (cooldown 5min)
           └── Não → Apenas exibe preview
```

---

## Diferenciais

* Detecção em tempo real com YOLOv8
* Associação inteligente EPI ↔ pessoa utilizando IoU
* Geração automática de evidências (imagens + logs)
* Sistema de alerta com envio de e-mail e controle de spam (cooldown)
* Estrutura pronta para integração com pipelines de treinamento (CVAT + YOLO)
* Aplicação prática inspirada em cenários industriais reais

---

## Demonstração

![alt text](email_blurred-1.png) ![alt text](blur2-1.png)

```
assets/demo.gif
```

---
---

## Instalação

```bash
git clone https://github.com/seu-usuario/seu-repo.git
cd seu-repo

pip install -r requirements.txt
```

---

## Configuração de Ambiente

Crie um arquivo `.env` na raiz do projeto:

```
EMAIL_SENHA=your_app_password
```

---

## Configuração de E-mail (Gmail)

1. Ative **verificação em duas etapas**
2. Gere uma **senha de app**
3. Configure no código:

```python
EMAIL_REMETENTE = "seuemail@gmail.com"
EMAIL_DESTINATARIO = "destino@email.com"
```

---

## Configuração de Câmera

```python
VIDEO_SOURCE = 0  # Webcam
```

ou

```python
VIDEO_SOURCE = "rtsp://user:pass@ip/..."
```

---

## Modelo de Detecção

Para utilizar um modelo treinado:

```python
MODEL_PATH = "best.pt"
```

Caso contrário, será utilizado o modelo padrão YOLOv8.

---

## Estrutura de Saída

```
dataset/
  infractions/       ← imagens capturadas

logs/
  ocorrencias_YYYYMMDD.csv   ← registros de infrações
  detector.log               ← logs técnicos
```

---

## Classes do Modelo

| ID | Label       | Tipo        |
| -- | ----------- | ----------- |
| 0  | person      | Pessoa      |
| 1  | hairnet     | EPI OK      |
| 2  | no_hairnet  | EPI ausente |
| 3  | mask        | EPI OK      |
| 4  | no_mask     | EPI ausente |
| 5  | boots       | EPI OK      |
| 6  | no_boots    | EPI ausente |
| 7  | coverall    | EPI OK      |
| 8  | no_coverall | EPI ausente |
| 9  | cellphone   | Infração    |
| 10 | earmuff     | EPI OK      |
| 11 | no_earmuff  | EPI ausente |

---

## Como Executar

```bash
python src/epi_detector.py
```

Pressione **ESC** para encerrar o sistema.

---

## Pipeline de Treinamento

1. Rodar sistema e coletar imagens em `dataset/infractions/`
2. Subir imagens no CVAT
3. Revisar e corrigir anotações
4. Treinar modelo YOLOv8
5. Substituir `MODEL_PATH = "best.pt"`

---

## Melhorias Futuras

* Integração com banco de dados (PostgreSQL)
* Dashboard de monitoramento (Power BI / Streamlit)
* API para integração com outros sistemas

---

## Observações

Este projeto é uma versão adaptada para fins de portfólio e não contém dados sensíveis ou informações confidenciais.

---

## Autor

Gabriel Martins
LinkedIn: https://www.linkedin.com/in/gabriel-martins-05b14a284?utm_source=share_via&utm_content=profile&utm_medium=member_android


---
