---
description: "Conecte o Rayforge aos serviços hospedados do Rayforge Cloud."
---

# Rayforge Cloud

O Rayforge Cloud conecta o Rayforge a serviços hospedados. O addon é um conector genérico: cada
serviço é independente, e novos serviços aparecerão aqui à medida que estiverem disponíveis.

## Serviços

- [Mapa de profundidade](depthmap.md) - transforma uma foto em um mapa de altura em tons de cinza
  para gravação com potência variável.
- [Assistente](assistant.md) - responde perguntas sobre o Rayforge com base no código-fonte e na
  documentação. Planejado.
- [Problemas](issues.md) - envia um relatório de problema e, opcionalmente, um pacote de depuração.
  Planejado.

## Configuração

Ative **Rayforge Cloud** em **Configurações - Addons**. Não é preciso uma conta: a primeira
solicitação a um serviço cria automaticamente um provedor Rayforge Cloud e emite uma chave de API
gratuita.

Uma chave de licença nas
[configurações do provedor Rayforge Cloud](../../application-settings/ai-provider.md) reivindica o
nível pago e aumenta os limites do servidor. O servidor verifica a chave, e o Rayforge a mantém
apenas no arquivo de configurações do addon, legível somente pelo proprietário.

## Servidor

Por padrão, o addon usa o servidor Rayforge Cloud em `https://ai.barebaric.com`. Uma instância
auto-hospedada pode ser configurada com a variável de ambiente `RAYFORGE_CLOUD_URL` ou editando a
URL base do provedor.
