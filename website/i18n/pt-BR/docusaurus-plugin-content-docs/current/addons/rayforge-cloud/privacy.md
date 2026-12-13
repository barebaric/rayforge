---
description: "Quais dados o Rayforge Cloud recebe e como são usados."
---

# Política de privacidade

O Rayforge Cloud é operado para o projeto Rayforge por Samuel Abels.

## Quais dados o Rayforge Cloud recebe

### Assistente

Quando você faz uma pergunta ao assistente, o Rayforge envia:

- sua mensagem e as mensagens recentes da conversa atual
- a versão do Rayforge
- a configuração do aplicativo e o perfil da máquina atual
- as últimas 100 mensagens de log

O Rayforge remove chaves de API, chaves de licença, senhas, tokens e outros segredos conhecidos
antes de enviar uma requisição. A remoção não pode garantir que todo valor sensível seja encontrado.
Ainda assim, o log e a configuração podem conter nomes de arquivos, detalhes do dispositivo ou
outras informações sobre a sua instalação. Não inclua informações pessoais ou confidenciais em uma
mensagem.

O assistente não recebe o seu projeto atual nem o conteúdo do seu desenho. O servidor não mantém um
histórico de conversas; ele usa as mensagens de cada requisição para produzir a resposta e registra
apenas a contagem de requisições para o seu limite diário.

O servidor também pode registrar informações derivadas de uma requisição, como se a pergunta revelou
um bug ou uma lacuna na documentação. Essas informações derivadas podem ser mantidas mesmo quando a
mensagem original não é.

### Mapa de profundidade

Quando você gera um mapa de profundidade, o Rayforge envia a imagem selecionada ao servidor. O
servidor devolve o mapa de altura gerado e contabiliza a requisição no seu limite diário.

### Relatórios de problemas

Quando você relata um problema, o Rayforge envia a descrição digitada, um endereço de e-mail
opcional, a versão do Rayforge e o despejo de depuração mostrado no diálogo. O despejo contém a
configuração do aplicativo, os perfis das máquinas, informações do sistema e das dependências, o log
da sessão atual e os dados de identificação de dispositivos. Por padrão, ele não contém o projeto
atual; se você ativar **Incluir projeto atual**, o arquivo do projeto é adicionado ao despejo.

O arquivo de depuração é armazenado no servidor do Rayforge Cloud e vinculado na issue.

Os relatórios são publicados como issues do GitHub no
[repositório do Rayforge](https://github.com/rayforge-org/rayforge/issues), então tudo o que você
incluir na descrição ou no despejo se torna público.

## Como os dados são usados

Os dados são usados para responder à sua pergunta, gerar a imagem solicitada, criar o relatório que
você pediu, aplicar limites de uso e diagnosticar problemas. Mensagens do assistente e relatórios de
problemas podem ser analisados, inclusive com ferramentas de IA, para melhorar versões futuras do
Rayforge.

## Prestadores de serviços

O serviço público Rayforge Cloud é executado em infraestrutura operada para o projeto Rayforge. O O
GitHub armazena os relatórios e os publica publicamente. O Rayforge Cloud não vende dados pessoais e
não os usa para publicidade.

## Suas escolhas

Você pode parar de usar os serviços a qualquer momento e desativar o addon em **Configurações -
Addons**. Um addon desativado deixa de enviar requisições. Você pode solicitar a exclusão de um
relatório pelo [repositório do Rayforge](https://github.com/rayforge-org/rayforge/issues).

## Alterações

Esta política pode ser atualizada quando os serviços mudarem. A versão atual é sempre publicada
nesta página.

Esta tradução é apenas informativa; a versão em inglês é a autoritativa.
