from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template("""
        Answer the question based only on the following context.
        Be specific and include any dates, numbers, or statistics mentioned.
        if the context does not contain the answer, clearly say 'No Answer Found' instead of giving random or guessed answer.
        Context:
        {context}

        Question: {question}

        Answer:
        """)